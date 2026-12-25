"""Measure parameter VJPs for a small fixed batch. No optimizer or weight updates."""

from contextlib import contextmanager
import math
import torch
from features import blocks
from geometry import load_link


@contextmanager
def matrices(layer):
    params = {
        k: p
        for k, p in layer.named_parameters()
        if p.ndim >= 2 and k != "mlp.gate.weight"
    }
    if not params or any(p.requires_grad for p in params.values()):
        raise ValueError("Expected frozen decoder matrices")
    try:
        for p in params.values():
            p.requires_grad_(True)
        yield params
    finally:
        for p in params.values():
            p.requires_grad_(False)


def accumulate(params, loss, opd, acc):
    for j, obj in enumerate((loss, opd)):
        grads = torch.autograd.grad(obj, tuple(params.values()), retain_graph=j == 0)
        for k, g in zip(params, grads):
            acc[k][j].add_(g)
        del grads


def metrics(a, b, dot):
    x, y = math.sqrt(a), math.sqrt(b)
    result = dict(
        link=x, opd=y, cos=dot / (x * y) if x * y else None, ratio=x / y if y else None
    )
    for scale in [1, 10, 30, 50]:
        length = math.sqrt(max(0, b + 2 * scale * dot + scale**2 * a))
        result[f"cos_opd_x{scale}"] = (
            (b + scale * dot) / (y * length) if y * length else None
        )
    return result


def measure(student, teacher, links, rows, args, vocab, index):
    from probe_link import objective_graph

    tokens = sum(len(r["ids"]) - r["start"] for r in rows)
    with matrices(blocks(student)[index - 1]) as params:
        acc = {
            k: [torch.zeros_like(p, dtype=torch.float32) for _ in range(2)]
            for k, p in params.items()
        }
        for row in rows:
            loss, opd, sites = objective_graph(
                student, teacher, links, row, args, vocab
            )
            accumulate(params, loss, opd, acc)
            del loss, opd, sites
        totals = {}
        for key, (a, b) in acc.items():
            a, b = a.flatten(), b.flatten()
            gram = torch.stack([a @ a, b @ b, a @ b]) / tokens**2
            group = (
                "routed"
                if "fused_experts" in key
                else "shared"
                if "shared_experts" in key
                else "mlp"
                if "mlp." in key
                else "attention"
            )
            for name in (group, "block", key):
                totals[name] = totals.get(name, 0) + gram
        return {name: metrics(*v.tolist()) for name, v in totals.items()}


def run(models, sl, tl, rows, args, opt, vocab, write):
    if (
        not opt.grad
        or min(opt.weight_blocks) < 1
        or max(opt.weight_blocks) > len(blocks(models[1]))
    ):
        raise ValueError("Check --grad and --weight-blocks")
    by_group = {}
    for group, i, row in rows:
        if len(row["ids"]) <= 384 and len(row["ids"]) - row["start"] <= 96:
            by_group.setdefault(group, []).append((i, row))
    if "cal_val" not in by_group:
        raise ValueError("Increase --cal for short responses")
    for group, pairs in by_group.items():
        subset = pairs[: opt.grad]
        print(group, "n", len(subset), "indices", [i for i, _ in subset], flush=True)
    for model, student in zip(["base", "final"], models[1:]):
        link = (
            sl if model == "base" else load_link(args.link, "student", opt.devices[2])
        )
        for index in opt.weight_blocks:
            for group, pairs in by_group.items():
                sample = pairs[: opt.grad]
                result = measure(
                    student,
                    models[0],
                    (link, tl),
                    [r for _, r in sample],
                    args,
                    vocab,
                    index,
                )
                write(
                    "weights",
                    dict(
                        model=model,
                        layer=index,
                        group=group,
                        indices=[i for i, _ in sample],
                        metrics=result,
                    ),
                )
                for k, v in result.items():
                    if k == "block" or (group == "cal_val" and "." not in k):
                        print(
                            model,
                            index,
                            group,
                            k,
                            *[
                                f"{key}={value:.4g}"
                                for key, value in v.items()
                                if value is not None
                            ],
                            flush=True,
                        )
    print("Done", opt.out)
