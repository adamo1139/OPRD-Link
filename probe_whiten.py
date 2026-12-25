"""Full-width regularized whitening on D9 conditional residuals."""

import torch
import torch.nn.functional as F
from probe_objectives import forward, tokens, losses, teacher_data

LOCAL = ("pool0", "conditional", "white_pool0", "white_conditional")
GLOBAL = ("cka", "power")
MIX = {
    "local_mix": ("pool0", "conditional"),
    "cka_mix": ("pool0", "conditional", "cka"),
    "white_mix": ("white_pool0", "white_conditional"),
}


def components(key):
    return MIX.get(key, (key,))


def fit_transform(total, second, n, ridge):
    mu = total / n
    cov = second / n - mu.mT @ mu
    cov = (cov + cov.mT) * 0.5
    scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    cov.diagonal(dim1=-2, dim2=-1).add_(ridge * scale[..., None])
    # W W^T = (cov + lambda I)^-1. Cosines equal symmetric ZCA cosines.
    L = torch.linalg.cholesky(cov)
    eye = torch.eye(L.size(-1), device=L.device, dtype=L.dtype)
    return mu, torch.linalg.solve_triangular(L.mT, eye, upper=True)


@torch.no_grad()
def fit(model, ref, rows, edges, work, ridge):
    levels = sorted({b for k in LOCAL[:2] for b in edges[k][1:]})
    sites = [2 * b for b in levels]
    d = ref.mean.size(-1)
    second = torch.zeros(len(sites), d, d, device=work)
    total = torch.zeros(len(sites), 1, d, device=work)
    n = 0
    for i, r in enumerate(rows):
        if i % 32 == 0:
            print("D19 covariance", i, len(rows), flush=True)
        x = forward(model, r)[0]
        y = ref.center(x, tokens(r))[1][sites].to(work)
        n += y.size(1)
        total.add_(y.sum(1, True))
        second.baddbmm_(y.mT, y)
    transforms = []
    for i in range(len(sites)):
        mu, w = fit_transform(total[i], second[i], n, ridge)
        transforms.append((mu.to(ref.mean.device), w.to(ref.mean.device)))
    # Reuse the same frozen token anchors, transformed with the same affine map.
    return {k: [transforms[levels.index(b)] for b in edges[k][1:]] for k in LOCAL[:2]}


@torch.no_grad()
def prepare(model, ref, rows, bank, indices, edges, work, ridge):
    transforms = fit(model, ref, rows, edges, work, ridge)
    parts = []
    for r, idx in zip(bank, indices):
        if idx:
            x = forward(model, r)[0]
            parts.append(ref.center(x, tokens(r))[1][:, idx])
    anchors = torch.cat(parts, 1)
    result = {}
    for k in LOCAL[:2]:
        ms, ws = zip(*transforms[k])
        mu, w = torch.stack(ms), torch.stack(ws)
        a = anchors[[2 * b for b in edges[k][1:]]]
        result[k] = (mu, w, F.normalize((a - mu) @ w, dim=-1).mT.contiguous())
    return result


def local_features(x, ref, r, edges, transform, names):
    c = ref.center(x, tokens(r))[1]
    result = {}
    for name in names:
        key = name.removeprefix("white_")
        sites = [2 * b for b in edges[key][1:]]
        y = c[sites]
        if key == "pool0":
            y = y.mean(1, True)
        if key == name:
            a = ref.anchors[1][sites]
        else:
            mu, w, a = transform[key]
            y = (y - mu) @ w
        result[name] = F.normalize(y, dim=-1) @ a
    return result


def graphs(models, refs, vocabs, r, edges, transforms, names):
    s, t = models
    global_names = [k for k in names if k in GLOBAL]
    local_names = [k for k in names if k in LOCAL]
    if global_names:
        data = teacher_data(models, refs, vocabs, r, edges, global_names)
        yield losses(s, refs[0], vocabs[0], r, data, global_names)
        del data
    if local_names:
        with torch.no_grad():
            targets = local_features(
                forward(t, r)[0], refs[1], r, edges, transforms[1], local_names
            )
        levels = list(range(1, len(edges["raw"])))
        y = local_features(
            forward(s, r, 1)[0],
            refs[0],
            r,
            dict(pool0=[0, *levels], conditional=[0, *levels]),
            transforms[0],
            local_names,
        )
        yield {
            k: len(tokens(r)) * F.mse_loss(v, targets[k].to(v.device))
            for k, v in y.items()
        }
