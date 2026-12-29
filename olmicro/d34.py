"""Frozen readout swaps on the same WikiText-2 windows used for OPRD evaluation."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_model

from prepare import PAIR, HASHES, digest
from train import blocks, load_transformers

from readouts import score, CASES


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


def embedding_swaps(models, windows):
    # Four letters: embedding, blocks, final norm, head. Keep D34 keys intact.
    results = {}
    for emb, body, cases in [
        ("T", "S", ("STT", "SSS")),
        ("T", "D", ("DTT", "DSS")),
        ("S", "T", ("TTT",)),
    ]:
        backbone = models[body].model
        original = backbone.embed_tokens
        try:
            backbone.embed_tokens = models[emb].model.embed_tokens
            for key, values in score(models, windows, cases).items():
                results[emb + key] = values
        finally:
            backbone.embed_tokens = original
    return results


def swap_report(scores):
    report = {}
    for candidate, reference in [
        ("TSTT", "STT"),
        ("TDTT", "DTT"),
        ("STTT", "TTT"),
        ("TSSS", "SSS"),
        ("TDSS", "DSS"),
        ("TDTT", "TSTT"),
        ("TDTT", "SSS"),
        ("TSTT", "SSS"),
    ]:
        delta = scores[candidate] - scores[reference]
        report[f"{candidate}_minus_{reference}"] = dict(
            delta_nll=delta.mean().item(), windows_improved=int((delta < 0).sum())
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--swap-embeddings", action="store_true")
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
    if a.swap_embeddings and (
        ckpt.name != "step_00100"
        or args.get("steps") != 100
        or args.get("smoke")
        or args.get("from_d33")
    ):
        parser.error("D36 requires the original D33 step 100")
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
    models = dict(S=student, D=d33, T=teacher)
    scores = score(models, windows)
    if a.swap_embeddings:
        scores.update(embedding_swaps(models, windows))
    report = summarize(scores)
    if a.swap_embeddings:
        report["swaps"] = swap_report(scores)
        report["key_order"] = (
            "Optional embedding, blocks, final norm, lm_head. Three letters use the native embedding."
        )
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
