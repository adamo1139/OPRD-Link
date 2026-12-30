"""Paired, full-vocabulary Dolma evaluation of the two D40 launcher runs."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_model

import dolma
import late
from prepare import PAIR, HASHES, digest
from train import load_transformers

EVAL_SEED = 4021
EVAL_WINDOWS = 512
RUNS = {"D40": ("200335", 0.05), "D41": ("214225", 0.0)}
NAMES = ("teacher", "student", *RUNS)


def heldout(size, configs, count, seed):
    used = torch.zeros(size, dtype=torch.bool)
    for cfg in configs:
        n = max(cfg["sequences"], cfg["calibration"])
        used[
            torch.randperm(size, generator=torch.Generator().manual_seed(cfg["seed"]))[
                :n
            ]
        ] = True
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    selected = order[~used[order]][:count]
    if count < 1 or len(selected) != count:
        raise ValueError("Invalid held-out window count")
    return selected, int(used.sum())


def checkpoints(root, sha):
    configs = []
    paths = {}
    for name, (stamp, alpha) in RUNS.items():
        run = root / "runs" / f"flexkd-d40-train-20261229-{stamp}"
        cfg = json.loads((run / "args.json").read_text())
        folder = run / "step_00500"
        if not (
            cfg["pair"] == PAIR
            and cfg["train_sha256"] == sha
            and cfg["flex_kd"]
            and cfg["flex_alpha"] == alpha
            and cfg["steps"] == 500
            and cfg["sequences"] == 4000
            and cfg["length"] == dolma.LENGTH
            and not cfg["smoke"]
            and (folder / "checkpoint_complete").is_file()
        ):
            raise ValueError(f"Unexpected {name} run: {run}")
        configs.append(cfg)
        paths[name] = folder / "model.safetensors"
    return configs, paths


def metrics(log_t, log_s, y):
    # All log probabilities are in nats. Sum over the entire vocabulary.
    d = log_t - log_s
    return torch.stack(
        [
            -log_s.gather(1, y[:, None]).sum(),
            (log_t.exp() * d).sum(),
            -(log_s.exp() * d).sum(),
            (log_s.argmax(-1) == log_t.argmax(-1)).sum(),
        ]
    )


@torch.no_grad()
def score(models, window):
    h = {
        k: m.model(window[None, :-1], use_cache=False).last_hidden_state[0]
        for k, m in models.items()
    }
    sums = torch.zeros(len(models), 4, dtype=torch.float64, device=window.device)
    for i in range(0, len(window) - 1, 128):
        y = window[1 + i : 1 + i + 128]

        def logp(k):
            return models[k].lm_head(h[k][i : i + 128]).float().log_softmax(-1)

        t = logp("teacher")
        for j, k in enumerate(models):
            sums[j] += metrics(t, t if k == "teacher" else logp(k), y)
    return sums / (len(window) - 1)


@torch.no_grad()
def window_nll(model, windows):
    """Same shifts, head chunks and reduction precision as score()."""
    was_training = model.training
    model.eval()
    try:
        values = torch.zeros(len(windows), dtype=torch.float64, device=windows.device)
        for i, window in enumerate(windows):
            h = model.model(window[None, :-1], use_cache=False).last_hidden_state[0]
            for z, y in zip(h.split(128), window[1:].split(128), strict=True):
                logp = model.lm_head(z).float().log_softmax(-1)
                values[i] -= logp.gather(1, y[:, None]).sum()
        return values / (windows.size(1) - 1)
    finally:
        model.train(was_training)


def gather_nll(model, windows, count, rank, world):
    values = torch.zeros(count, dtype=torch.float64, device=windows.device)
    values[rank::world] = window_nll(model, windows)
    if world > 1:
        dist.all_reduce(values)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite Dolma NLL")
    return values.cpu()


def dolma_metrics(values, baseline, teacher_nll):
    delta = values - baseline
    nll = values.mean().item()
    gap = baseline.mean().item() - teacher_nll
    result = dict(
        dolma_nll=nll,
        dolma_ppl=math.exp(nll),
        dolma_delta_vs_student=delta.mean().item(),
        dolma_teacher_nll=teacher_nll,
    )
    if len(delta) > 1:
        result["dolma_paired_se"] = delta.std().item() / math.sqrt(len(delta))
    if gap > 0:
        result["dolma_gap_closed_pct"] = -100 * delta.mean().item() / gap
    return result


def report(rows, names=NAMES):
    if not torch.isfinite(rows).all():
        raise ValueError("Nonfinite evaluation")
    result = {}
    for i, k in enumerate(names):
        nll, fwd, rev, agree = rows[:, i].mean(0).tolist()
        delta = rows[:, i, 0] - rows[:, 1, 0]
        result[k] = dict(
            nll=nll,
            ppl=math.exp(nll),
            forward_kl=fwd,
            reverse_kl=rev,
            top1=agree,
            delta_vs_student=delta.mean().item(),
            paired_se=delta.std().item() / math.sqrt(len(delta))
            if len(delta) > 1
            else None,
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", type=int, default=EVAL_WINDOWS)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--audit-delta", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--d43", type=Path)
    group.add_argument("--d44", type=Path)
    group.add_argument("--d45", type=Path)
    group.add_argument("--d46", type=Path)
    group.add_argument("--late-baseline", action="store_true")
    a = p.parse_args()
    rank, world, local = [
        int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    ]
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    mix, manifest = dolma.load(a.root)
    use_late = a.late_baseline or a.d46 is not None
    configs, paths = (
        ([dict(seed=221, sequences=4000, calibration=128)], {})
        if use_late
        else ([], {})
        if a.audit_delta
        else checkpoints(a.root, manifest["sha256"])
    )
    candidate = a.d44 or a.d43
    label = "D44" if a.d44 else "D43"
    if a.d45 or a.d46:
        candidate = a.d45 or a.d46
        label = "D46" if use_late else "D45"
        cfg = json.loads((candidate / "args.json").read_text())
        folder = candidate / f"step_{cfg['steps']:05d}"
        prompts = json.loads((candidate / "prompt_ids.json").read_text())
        check_ids, _ = heldout(len(mix), configs, a.windows, a.seed)
        if not (
            cfg["objective"] == "link_v02_top16"
            and cfg["train_sha256"] == manifest["sha256"]
            and cfg["pair"] == (late.LATE_PAIR if use_late else PAIR)
            and not cfg["smoke"]
            and (folder / "checkpoint_complete").is_file()
            and len(prompts) == cfg["sequences"]
            and set(prompts).isdisjoint(check_ids.tolist())
        ):
            raise ValueError(f"Invalid {label} checkpoint or Dolma overlap")
        paths[label] = folder / "model.safetensors"
    elif candidate:
        cfg = json.loads((candidate / "args.json").read_text())
        folder = candidate / "step_00500"
        if not (
            cfg["objective"] == "delta_cka_reverse_kl"
            and cfg["train_sha256"] == manifest["sha256"]
            and cfg["pair"] == PAIR
            and cfg["steps"] == 500
            and (not a.d44 or (cfg["debiased"] and cfg["delta_alpha"] == 10))
            and (folder / "checkpoint_complete").is_file()
            and all(
                cfg[k] == configs[1][k]
                for k in ("seed", "sequences", "batch", "length", "lr")
            )
        ):
            raise ValueError(f"{label} must match D41")
        paths[label] = folder / "model.safetensors"
    source = late.DIRECTORY if use_late else "student"
    names = ("teacher", "student", *paths)
    ids, excluded = heldout(len(mix), configs, a.windows, a.seed)
    factory = load_transformers()
    if rank == 0:
        a.out.mkdir()
        for name, sha in (late.LATE_HASHES if use_late else HASHES).items():
            if (
                name.startswith(("student/", "teacher/"))
                and digest(a.root / name.replace("student/", source + "/")) != sha
            ):
                raise ValueError(f"Unexpected file {name}")
        if not a.audit_delta:
            print(
                f"Excluded {excluded} training windows. Evaluating {len(ids)} on {world} GPUs.",
                flush=True,
            )
    else:
        dist.barrier()
    models = {}
    for name in names:
        m = factory.from_pretrained(
            a.root / ("teacher" if name == "teacher" else source),
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        if name in paths:
            load_model(m, str(paths[name]), strict=True, device="cpu")
        models[name] = m.cuda().eval().requires_grad_(False)
    if rank == 0:
        dist.barrier()
    if a.audit_delta:
        from audit_delta import audit

        audit(a, models, mix, manifest, rank, world)
        dist.barrier()
        dist.destroy_process_group()
        return
    rows = torch.zeros(len(ids), len(models), 4, dtype=torch.float64, device="cuda")
    for i in range(rank, len(ids), world):
        rows[i] = score(
            models, torch.from_numpy(mix[ids[i].item()]).to("cuda", torch.long)
        )
    dist.all_reduce(rows)
    if rank == 0:
        rows = rows.cpu()
        summary = report(rows, names)
        if candidate and not use_late:
            diff = rows[:, -1, 0] - rows[:, -2, 0]
            summary[label]["delta_vs_d41"] = diff.mean().item()
            summary[label]["se_vs_d41"] = (
                diff.std().item() / len(diff) ** 0.5 if len(diff) > 1 else None
            )
            print(
                f"{label} minus D41 NLL, paired SE:",
                summary[label]["delta_vs_d41"],
                summary[label]["se_vs_d41"],
            )
        data = dict(
            pair=late.LATE_PAIR if use_late else PAIR,
            dataset_sha256=manifest["sha256"],
            seed=a.seed,
            excluded=excluded,
            targets=len(ids) * dolma.LENGTH,
            paths={k: str(v) for k, v in paths.items()},
            windows=ids.tolist(),
            metrics=summary,
            window_nll={k: rows[:, i, 0].tolist() for i, k in enumerate(names)},
        )
        out = a.out / "report.json"
        out.write_text(json.dumps(data, indent=2, allow_nan=False))
        print("model        NLL       PPL     delta     SE    KL(T||M) KL(M||T)   top1")
        for k, r in summary.items():
            se = "n/a" if r["paired_se"] is None else f"{r['paired_se']:.5f}"
            print(
                f"{k:8} {r['nll']:8.5f} {r['ppl']:8.3f} {r['delta_vs_student']:+8.5f} {se:>7} {r['forward_kl']:8.5f} {r['reverse_kl']:8.5f} {r['top1']:7.2%}"
            )
        print(out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
