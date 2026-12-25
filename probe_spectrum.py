"""Full attention matrices in FP32, with truncated source SVD controls."""

from collections import defaultdict
import torch
from probe_component_grad import group

FULL = ("raw", "pool0", "conditional", "attention", "power", "top16")
OOD = ("forward_kl", "nll")
RANKS = (0, 1, 4, 16, 64)


def collect(obj, params, coords, full, domain=None):
    rows = {k: [] for k in params}
    for i, (name, loss) in enumerate(obj.items()):
        gs = torch.autograd.grad(
            loss,
            tuple(params.values()),
            allow_unused=True,
            retain_graph=i + 1 < len(obj),
        )
        for k, g in zip(params, gs):
            idx = coords[k]
            if g is None:
                rows[k].append(torch.zeros(len(idx), device=idx.device))
                continue
            rows[k].append(
                g.flatten().index_select(0, idx).float() * (g.numel() / len(idx)) ** 0.5
            )
            if group(k[1]) == "attention" and (domain or name in FULL):
                key = (domain, name)
                if key not in full[k]:
                    full[k][key] = torch.zeros_like(
                        g, device="cpu", dtype=torch.float32
                    )
                full[k][key].add_(g.detach().cpu())
        del gs, g
    return {k: torch.stack(v).cpu() for k, v in rows.items()}


def spectrum(full, dev, domains, analysis):
    totals = defaultdict(list)
    detail = {}
    for (layer, key), values in full.items():
        name = f"{layer + 1:02d}/attention"
        refs = [(d, m) for d in domains for m in OOD]
        ys = torch.stack([values[k].flatten() for k in refs]).to(dev)
        norms = ys.square().sum(1)
        for (domain, label), mat in values.items():
            if domain:
                continue
            x = mat.to(dev).reshape(mat.size(0), -1)
            u, s, v = torch.linalg.svd(x, full_matrices=False)
            e = s.square()
            total = e.sum()
            if not total:
                continue
            pct = (
                x.square().flatten().topk(max(1, x.numel() // 1000)).values.sum()
                / total
            )
            detail[f"{layer + 1:02d}/{key}/{label}"] = dict(
                pr=float(1 / (e / total).square().sum()),
                max_coord=float(x.abs().max().square() / total),
                top_001=float(pct),
                energy={k: float(e[:k].sum() / total) for k in RANKS[1:]},
            )
            residual = x.clone()
            start = 0
            for k in RANKS:
                if k:
                    residual.addmm_(u[:, start:k] * s[start:k], v[start:k], alpha=-1)
                    if k >= len(s):
                        residual.zero_()
                start = k
                totals[name, label, k].append(
                    torch.cat(
                        [
                            total[None],
                            residual.square().sum()[None],
                            norms,
                            ys @ residual.flatten(),
                        ]
                    )
                    .cpu()
                    .double()
                )
        print("D12", layer + 1, key, flush=True)
    rows = []
    for (name, label, k), vals in totals.items():
        a = sum(vals)
        total, left = a[:2]
        norm, dot = a[2:].chunk(2)
        for i, (d, m) in enumerate(refs):
            den = (left * norm[i]).sqrt()
            rows.append(
                dict(
                    group=name,
                    objective=label,
                    rank=k,
                    domain=d,
                    metric=m,
                    remaining=float(left / total),
                    full=float(dot[i] / den) if den else None,
                    sketch=analysis[name]["transfer"][d][label][m],
                )
            )
    return dict(matrices=detail, transfer=rows)
