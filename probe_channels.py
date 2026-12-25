"""Exact pooled attention gradients and effective ranks, D16–D18."""

from collections import defaultdict
import torch
from features import blocks
from probe_whiten import GLOBAL, LOCAL, MIX, graphs
from probe_objectives import teacher_data, losses, tokens
from probe_spectrum import OOD


def projections(model, indices):
    result = {}
    for i in indices:
        layer = blocks(model)[i - 1]
        a = getattr(layer, "attention", None)
        if a is not None and hasattr(a, "query_key_value"):
            h = a.head_dim
            sizes = [
                h * a.num_heads,
                h * a.num_key_value_heads,
                h * a.num_key_value_heads,
            ]
            p = a.query_key_value.weight
            if sum(sizes) != p.size(0):
                raise ValueError("Unexpected fused QKV shape")
            result[p] = (i, h, list(zip("QKV", sizes)))
            out = a.dense.weight
        else:
            a = layer.self_attn
            h = a.head_dim
            for k, proj in zip("QKV", (a.q_proj, a.k_proj, a.v_proj)):
                result[proj.weight] = (i, h, [(k, proj.weight.size(0))])
            out = a.o_proj.weight
        result[out] = (i, h, [("O", out.size(0))])
    return result


def split(x, spec):
    _, _, parts = spec
    return dict(zip([k for k, _ in parts], x.split([n for _, n in parts])))


def stats(x, h, output=False):
    e = x.float().square()
    energy = e.sum()
    if not energy:
        return dict(energy=0.0, pr=None)
    if not energy.isfinite():
        raise ValueError("Nonfinite matrix")

    def top(z):
        v, j = z.topk(min(8, len(z)))
        return list(zip(j.tolist(), (v / energy).tolist()))

    cols = e.sum(0)
    rows = e.sum(1)
    heads = (cols if output else rows).reshape(-1, h).sum(1)
    # Exact participation ratio without an iterative SVD.
    y = x.float() / energy.sqrt()
    small = y @ y.mT if y.size(0) <= y.size(1) else y.mT @ y
    spectrum = torch.linalg.eigvalsh(small).flip(0).clamp_min(0)
    return dict(
        cumulative=[float(spectrum[:k].sum() / spectrum.sum()) for k in (1, 4, 16, 64)],
        energy=float(energy),
        pr=float(1 / small.square().sum()),
        heads=top(heads),
        inputs=top(cols),
        outputs=top(rows),
        top_001=float(
            e.flatten().topk(max(1, e.numel() // 1000)).values.sum() / energy
        ),
    )


def observe_step(specs, record, work):
    def observe(p, g, old, master, new):
        if p not in specs:
            return
        spec = specs[p]
        for stage, x in (
            ("grad", g),
            ("adam", master - old.float()),
            ("bf16", new.float() - old.float()),
        ):
            for k, y in split(x, spec).items():
                record.setdefault(f"{spec[0]:02d}/{k}", {})[stage] = stats(
                    y.to(work), spec[1], k == "O"
                )

    return observe


def accumulate(acc, params, objs, work):
    for i, (name, loss) in enumerate(objs.items()):
        gs = torch.autograd.grad(
            loss, params, allow_unused=True, retain_graph=i < len(objs) - 1
        )
        if name not in acc:
            acc[name] = [
                torch.zeros_like(p, device=work, dtype=torch.float32) for p in params
            ]
        for a, g in zip(acc[name], gs):
            if g is not None:
                a.add_(g.to(work))
        del gs


def cosine(source, refs):
    # Accumulate matrix-level dot products without concatenating blocks.
    x = source.flatten()
    return (
        torch.stack(
            [
                x.square().sum(),
                *[v.square().sum() for v in refs],
                *[x @ v.flatten() for v in refs],
            ]
        )
        .cpu()
        .double()
    )


def summarize(specs, source, targets, n):
    channels = {}
    metrics = {}
    for label, values in source.items():
        sums = defaultdict(list)
        for j, (p, spec) in enumerate(specs.items()):
            prefix = f"{spec[0]:02d}"
            refs = [split(ys[j], spec) for ys in targets.values()]
            for k, x in split(values[j], spec).items():
                name = prefix + "/" + k
                channels.setdefault(name, {})[label] = stats(x / n, spec[1], k == "O")
                m = cosine(x, [r[k] for r in refs])
                for grp in (name, prefix + "/attention", "all"):
                    sums[grp].append(m)
        for grp, v in sums.items():
            a = sum(v)
            norm, dot = a[1:].chunk(2)
            den = (a[0] * norm).sqrt()
            metrics.setdefault(grp, {})[label] = dict(
                norm=float(a[0].sqrt() / n),
                cos={
                    d: float(z / b) if b else None for d, z, b in zip(targets, dot, den)
                },
            )
    return dict(channels=channels, transfer=metrics)


def measure(models, refs, vocabs, edges, transforms, rows, domains, specs, work):
    params = list(specs)
    source = {}
    targets = {}
    try:
        for p in params:
            p.requires_grad_(True)
        for i, r in enumerate(rows):
            if i % 8 == 0:
                print("D16–17", i, len(rows), flush=True)
            for obj in graphs(
                models, refs, vocabs, r, edges, transforms, GLOBAL + LOCAL
            ):
                accumulate(source, params, obj, work)
                del obj
        for key, terms in MIX.items():
            source[key] = [
                sum(v) / len(terms) for v in zip(*(source[t] for t in terms))
            ]
        for d, examples in domains.items():
            print("Transfer", d, len(examples), flush=True)
            acc = {}
            for r in examples:
                data = teacher_data(models, refs, vocabs, r, edges, OOD)
                obj = losses(models[0], refs[0], vocabs[0], r, data, OOD)
                accumulate(acc, params, obj, work)
                del obj, data
            targets.update({d + "/" + k: v for k, v in acc.items()})
    finally:
        for p in params:
            p.requires_grad_(False)
    return summarize(specs, source, targets, sum(len(tokens(r)) for r in rows))
