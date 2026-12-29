"""Read-only gradient probes on D43 snapshots, using matched training batches."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
from safetensors.torch import load_model

import dolma
from delta import DeltaKD, mapping
from prepare import digest
from train import load_transformers


def profile(model, windows, teacher, alpha):
    # Separate gradients of the actual weighted terms. Average across ranks
    # BEFORE taking norms. Geometry has no path to lm_head or final norm.
    params = dict(model.student.named_parameters())
    feature, kl = model(windows, teacher)
    geo = torch.autograd.grad(
        alpha * feature, tuple(params.values()), retain_graph=True, allow_unused=True
    )
    logits = torch.autograd.grad(kl, tuple(params.values()))
    device = kl.device
    sums = {}
    world = dist.get_world_size() if dist.is_initialized() else 1
    for name, g, k in zip(params, geo, logits, strict=True):
        group = (
            ".".join(name.split(".")[:3])
            if name.startswith("model.layers.")
            else name.rsplit(".", 1)[0]
        )
        acc = sums.setdefault(group, torch.zeros(3, device=device))
        for i in range(0, k.numel(), 4194304):
            sl = slice(i, i + 4194304)
            x = k.flatten()[sl].float()
            y = g.flatten()[sl].float() if g is not None else torch.zeros_like(x)
            pair = torch.stack([x, y])
            if world > 1:
                dist.all_reduce(pair)
                pair.div_(world)
            x, y = pair.unbind()
            acc.add_(torch.stack([x.dot(x), y.dot(y), x.dot(y)]))
    sums["blocks"] = sum(v for n, v in sums.items() if n.startswith("model.layers."))
    sums["all"] = sum(v for n, v in sums.items() if n != "blocks")
    values = torch.stack([feature.detach(), kl.detach()])
    if world > 1:
        dist.all_reduce(values)
        values.div_(world)
    result = dict(delta_cka=1 - values[0].item(), reverse_kl=values[1].item())
    for name, (kk, gg, kg) in zip(
        sums, torch.stack(list(sums.values())).tolist(), strict=True
    ):
        a, b = kk**0.5, gg**0.5
        result[name] = dict(
            kl_norm=a,
            weighted_delta_norm=b,
            share=b / (a + b) if a + b else None,
            cosine=kg / (a * b) if a * b else None,
            combined_norm=max(0, kk + gg + 2 * kg) ** 0.5,
        )
    return result


def history(rows):
    print("steps      delta_cka  delta_loss  reverse_kl  grad_norm  eval_nll(last)")
    for i in range(0, len(rows), 50):
        part = rows[i : i + 50]
        vals = [
            mean(r[key] for r in part)
            for key in ("delta_cka", "delta_loss", "reverse_kl", "grad_norm")
        ]
        nll = next(
            (r["eval_nll"] for r in reversed(part) if "eval_nll" in r), float("nan")
        )
        print(f"{i + 1:3d}-{i + len(part):3d}", *(f"{v:10.6f}" for v in vals + [nll]))


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "run"):
        p.add_argument("--" + key, type=Path, required=key != "run")
    p.add_argument("--batches", nargs="+", type=int, default=[1, 151, 301, 451])
    p.add_argument("--experiment", choices=("d43", "d44"), default="d43")
    a = p.parse_args()
    rank = int(os.environ["RANK"])
    run = a.run
    if not run:
        run = max(
            d.parents[1]
            for d in (a.root / "runs").glob(
                f"delta-{a.experiment}-train-*/step_*/checkpoint_complete"
            )
        )
    cfg = json.loads((run / "args.json").read_text())
    world = int(os.environ["WORLD_SIZE"])
    if (
        cfg["objective"] != "delta_cka_reverse_kl"
        or cfg["batch"] != world
        or cfg["micro"] != 1
    ):
        p.error("Use original GPU count and microbatch 1")
    rows = [
        r
        for r in map(json.loads, (run / "metrics.jsonl").read_text().splitlines())
        if r["step"]
    ]
    if [r["step"] for r in rows] != list(range(1, cfg["steps"] + 1)) or not all(
        1 <= i <= len(rows) for i in a.batches
    ):
        p.error("Incomplete log or invalid batch IDs")
    alpha = cfg["delta_alpha"]
    if rank == 0:
        print(run, "alpha", alpha, "debiased", cfg["debiased"])
        history(rows)
    factory = load_transformers()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    mix, meta = dolma.load(a.root)
    path = Path(cfg["delta_map"])
    if digest(path) != cfg["delta_map_sha256"]:
        raise ValueError("D42 map changed")
    w = mapping(path, meta["sha256"], cfg["seed"], cfg["sequences"], cfg["debiased"])
    order = torch.randperm(
        len(mix), generator=torch.Generator().manual_seed(cfg["seed"])
    )

    def load(name):
        return factory.from_pretrained(
            a.root / name,
            local_files_only=True,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).cuda()

    teacher = load("teacher").eval().requires_grad_(False)
    student = load("student").requires_grad_(True)
    model = DeltaKD(student, w.cuda(), cfg["debiased"]).train()
    snapshots = [(0, None)]
    for folder in (run / "rolling", run):
        snapshots.extend(
            (int(f.parent.name[5:]), f.parent)
            for f in sorted(folder.glob("step_*/checkpoint_complete"))
        )
    report = []
    for step, folder in snapshots:
        if folder:
            load_model(
                student, str(folder / "model.safetensors"), strict=True, device="cpu"
            )
        probes = []
        for i in a.batches:
            ix = order[(i - 1) * world + rank].item()
            windows = torch.from_numpy(mix[ix : ix + 1]).to(
                device="cuda", dtype=torch.long
            )
            r = profile(model, windows, teacher, alpha)
            probes.append(r)
            if rank == 0:
                report.append(dict(snapshot=step, batch=i, **r))
                if i == step + 1:
                    print(
                        f"Replay step {i}, probe/log",
                        *(
                            f"{k}={v:.6f}/{rows[i - 1][k]:.6f}"
                            for k, v in dict(
                                delta_cka=r["delta_cka"],
                                reverse_kl=r["reverse_kl"],
                                grad_norm=r["all"]["combined_norm"],
                            ).items()
                        ),
                    )
        if rank == 0:
            print(
                f"snapshot {step} matched batches: CKA {mean(r['delta_cka'] for r in probes):.6f} KL {mean(r['reverse_kl'] for r in probes):.6f}"
            )
            for group in ("all", "blocks"):

                def avg(key):
                    return mean(r[group][key] for r in probes)

                cos = [
                    r[group]["cosine"] for r in probes if r[group]["cosine"] is not None
                ]
                print(
                    f"{group:6s} KL norm {avg('kl_norm'):.6f} weighted delta norm {avg('weighted_delta_norm'):.6f} share {avg('share'):.2%} cosine {mean(cos) if cos else float('nan'):+.4f}"
                )
    if rank == 0:
        a.out.mkdir()
        dest = a.out / "report.json"
        dest.write_text(
            json.dumps(
                dict(run=str(run), alpha=alpha, probes=report),
                allow_nan=False,
                indent=2,
            )
        )
        print(dest)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
