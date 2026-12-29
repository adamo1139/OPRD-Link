"""Frozen readout swaps on the same WikiText-2 windows used for OPRD evaluation."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_model

from prepare import PAIR, HASHES, digest
from train import blocks, load_transformers

# Backbone, final norm and output projection. D33 kept both readout modules frozen.
CASES = ("SSS", "STT", "DSS", "DTT", "DST", "DTS", "TTT")


@torch.no_grad()
def score(models, windows):
    results = {key: [] for key in CASES}
    for backbone, model in models.items():
        keys = [key for key in CASES if key[0] == backbone]
        for x in windows.split(4):
            residual = []
            # Reapply either norm to its input, never to an already normalized state.
            handle = model.model.norm.register_forward_pre_hook(
                lambda module, args: residual.append(args[0])
            )
            try:
                model.model(x, use_cache=False)
            finally:
                handle.remove()
            (raw,) = residual
            y = x[:, 1:].flatten()
            for key in keys:
                z = models[key[1]].model.norm(raw)[:, :-1].flatten(0, 1)
                head = models[key[2]].lm_head
                losses = torch.cat(
                    [
                        F.cross_entropy(head(h).float(), label, reduction="none")
                        for h, label in zip(z.split(256), y.split(256), strict=True)
                    ]
                )
                results[key].append(losses.view(len(x), -1).double().mean(1).cpu())
    values = {key: torch.cat(rows) for key, rows in results.items()}
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise FloatingPointError("Nonfinite NLL")
    return values


@torch.no_grad()
def row_cosine(a, b):
    if a.shape != b.shape:
        raise ValueError("Incompatible readout shapes")
    vals = []
    for x, y in zip(a.split(2048), b.split(2048), strict=True):
        x, y = x.float(), y.float()
        valid = (x.norm(dim=1) > 0) & (y.norm(dim=1) > 0)
        vals.append(F.cosine_similarity(x, y, dim=1)[valid])
    c = torch.cat(vals)
    return dict(
        rows=c.numel(),
        excluded=len(a) - c.numel(),
        mean=c.mean().item(),
        median=c.median().item(),
    )


def summarize(scores):
    means = {k: v.mean().item() for k, v in scores.items()}
    delta_s = scores["DSS"] - scores["SSS"]
    delta_t = scores["DTT"] - scores["STT"]
    return dict(
        nll=means,
        student_readout_delta=delta_s.mean().item(),
        teacher_readout_delta=delta_t.mean().item(),
        delta_difference=(delta_t - delta_s).mean().item(),
        teacher_readout_windows_improved=int((delta_t < 0).sum()),
        best_d33_minus_start=min(means[k] for k in CASES if k.startswith("D"))
        - means["SSS"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    a = parser.parse_args()
    if a.checkpoint is None:
        candidates = sorted(
            a.root.glob("runs/d33-rms-normalized-*/step_00100/checkpoint_complete")
        )
        if not candidates:
            parser.error(
                "No completed D33 step 100. Pass a checkpoint directory explicitly."
            )
        a.checkpoint = candidates[-1].parent
    ckpt = a.checkpoint.resolve(strict=True)
    print("D33", ckpt, flush=True)
    if not (ckpt / "checkpoint_complete").is_file():
        parser.error("Incomplete checkpoint")
    run = ckpt.parent.parent if ckpt.parent.name == "rolling" else ckpt.parent
    args = json.loads((run / "args.json").read_text())
    if not args.get("normalized") or args.get("pair") != PAIR:
        parser.error("Expected normalized run with the pinned Olmicro pair")
    for name, value in HASHES.items():
        if digest(a.root / name) != value:
            raise ValueError(f"Corrupt input {name}, rerun prepare")
    factory = load_transformers()

    def load(role):
        return (
            factory.from_pretrained(
                a.root / role,
                local_files_only=True,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )

    student, teacher, d33 = load("student"), load("teacher"), load("student")
    load_model(d33, str(ckpt / "model.safetensors"), strict=True, device="cpu")
    if not (
        torch.equal(student.lm_head.weight, d33.lm_head.weight)
        and torch.equal(student.model.norm.weight, d33.model.norm.weight)
    ):
        raise ValueError("D33 readout differs from student")
    windows = blocks(a.root).cuda()
    scores = score(dict(S=student, D=d33, T=teacher), windows)
    report = summarize(scores)
    report.update(
        checkpoint=str(ckpt),
        pair=PAIR,
        windows=len(windows),
        targets=len(windows) * (windows.shape[1] - 1),
        cosines={},
    )
    for key, left, right in [
        ("ST", student, teacher),
        ("DT", d33, teacher),
        ("DS", d33, student),
    ]:
        report["cosines"][key + "_embedding"] = row_cosine(
            left.model.embed_tokens.weight, right.model.embed_tokens.weight
        )
    report["cosines"]["ST_lm_head"] = row_cosine(
        student.lm_head.weight, teacher.lm_head.weight
    )
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    step = int(ckpt.name.split("_")[-1])
    refs = {"SSS": rows[0]["initial_nll"], "TTT": rows[0]["teacher_nll"]}
    refs.update(
        {"DSS": r["eval_nll"] for r in rows if r["step"] == step and "eval_nll" in r}
    )
    report["control_diff"] = {k: report["nll"][k] - v for k, v in refs.items()}
    print(json.dumps(report, indent=2, allow_nan=False))
    report["window_nll"] = {k: v.tolist() for k, v in scores.items()}
    a.out.mkdir(parents=True)
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if any(abs(v) > 0.001 for v in report["control_diff"].values()):
        raise RuntimeError(
            "NLL control mismatch > 0.001, inspect report before interpreting swaps"
        )


if __name__ == "__main__":
    main()
