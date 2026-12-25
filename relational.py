"""Full-width relational probes. Rows alternate residual input, post-attention, output."""

import torch
import torch.nn.functional as F

from features import capture, feature


def trajectory(model, row, device):
    states, aux, last, _ = capture(model, [row], device, extras=True, mid_residual=True)
    path = [states[-1].float()]
    for i in range(len(aux)):
        attn = feature(states, i, "attention", aux)
        mid = aux[i].get("mid")
        if mid is None:
            mid = path[-1] + attn
        path.extend([mid.float(), states[i].float()])
    return torch.stack(path), last


def pool(x, size):
    """Mean over consecutive positions, including a short final window."""
    if size == 1:
        return x
    if size == 0 or size >= x.size(1):
        return x.mean(1, keepdim=True)
    end = x.size(1) // size * size
    full = x[:, :end].unflatten(1, (-1, size)).mean(2)
    if end == x.size(1):
        return full
    return torch.cat([full, x[:, end:].mean(1, keepdim=True)], 1)


class Reference:
    """Frozen per-site conditional means with shrinkage to the training mean."""

    def __init__(self, keys, shrink):
        self.keys = {k: i for i, k in enumerate(keys)}
        self.shrink = shrink
        self.total = None
        self.n = 0

    def index(self, ids, device):
        return torch.tensor(
            [self.keys.get(i, len(self.keys)) for i in ids], device=device
        )

    @torch.no_grad()
    def update(self, x, ids):
        if self.total is None:
            self.total = x.new_zeros(len(x), len(self.keys) + 1, x.size(2))
            self.count = x.new_zeros(len(self.keys) + 1)
        idx = self.index(ids, x.device)
        self.total.index_add_(1, idx, x)
        self.count.index_add_(0, idx, x.new_ones(len(ids)))
        self.n += len(ids)

    @torch.no_grad()
    def finish(self, anchors, ids):
        self.mean = self.total.sum(1, keepdim=True) / self.n
        self.total.sub_(self.count[None, :, None] * self.mean)
        self.total.div_(self.count[None, :, None] + self.shrink)
        self.total[:, -1].zero_()
        self.anchors = [
            F.normalize(v, dim=-1).mT.contiguous() for v in self.center(anchors, ids)
        ]

    def center(self, x, ids):
        h = x - self.mean
        return h, h - self.total.index_select(1, self.index(ids, x.device))

    def features(self, x, ids, scales):
        raw, cond = self.center(x, ids)
        h = F.normalize(raw[2::2], dim=-1)
        g = h @ h.mT
        pos = torch.triu_indices(len(ids), len(ids), 1, device=x.device)
        result = {"within": g[:, pos[0], pos[1]], "raw": h @ self.anchors[0][2::2]}
        for size in scales:
            k = F.normalize(pool(cond, size), dim=-1) @ self.anchors[1]
            result["conditional" if size == 1 else f"pool{size}"] = k[2::2]
            if size == 1:
                result["attention"] = k[1::2] - k[:-1:2]
                result["ffn"] = k[2::2] - k[1::2]
        return {q: v.flatten(1) for q, v in result.items()}


FLOW = ("attention", "ffn")


def segment_cost(s, t, flow):
    """Mean square error for every student layer and teacher interval [a,b)."""
    m, n = len(s), len(t)
    if flow:
        t = t.cumsum(0)
    # Pairwise dot products avoid materializing [m,n,n,positions,anchors].
    p = F.pad(t, (0, 0, 1, 0))
    ss = s.square().sum(1)[:, None, None]
    st = s @ p.T
    tt = p @ p.T
    if flow:
        d = tt.diag()[:, None] + tt.diag()[None, :] - 2 * tt
        e = ss + d - 2 * (st[:, None, :] - st[:, :, None])
    else:
        e = (ss + tt.diag()[None, None, :] - 2 * st[:, None, :]).expand(m, n + 1, n + 1)
    return e.clamp_min(0) / s.size(1)


def partition(cost):
    """Exact minimum-cost ordered partition. Each teacher block is used once."""
    m, n, _ = cost.shape
    n -= 1
    if n < m or not cost.isfinite().all():
        raise ValueError("Need finite costs and teacher at least as deep as student")
    c = cost.double().cpu()
    best = {0: (0.0, [0])}
    for i in range(m):
        best = {
            b: min(
                (v + float(c[i, a, b]), path + [b])
                for a, (v, path) in best.items()
                if a < b
            )
            for b in range(i + 1, n - m + i + 2)
        }
    return best[n][1]


def target(t, edges, flow):
    if flow:
        p = F.pad(t.cumsum(0), (0, 0, 1, 0))
        return p[edges[1:]] - p[edges[:-1]]
    return t[[b - 1 for b in edges[1:]]]
