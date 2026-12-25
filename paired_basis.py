"""Fit layer bases from paired features without independent PCA."""

import torch
from features import capture, feature, microbatches


class Cross:
    """One cross-covariance per layer against the opposite depth average."""

    def __init__(self, layers, width, other, device):
        self.mean = torch.zeros(layers, width, device=device)
        self.pool = torch.zeros(other, device=device)
        self.cross = torch.zeros(layers, width, other, device=device)
        self.count = 0

    def update(self, x, pool):
        n = pool.size(0)
        dx = x.mean(1) - self.mean
        dy = pool.mean(0) - self.pool
        xc = x - x.mean(1, keepdim=True)
        yc = pool - pool.mean(0)
        factor = self.count * n / (self.count + n)
        self.cross.baddbmm_(xc.mT, yc.expand(len(x), -1, -1))
        self.cross.baddbmm_(dx.unsqueeze(2), dy.expand(len(x), 1, -1), alpha=factor)
        self.count += n
        self.mean.add_(dx, alpha=n / self.count)
        self.pool.add_(dy, alpha=n / self.count)

    def finish(self, dim):
        if self.count <= dim or dim > min(self.cross.shape[1:]):
            raise ValueError("Too few tokens or dimensions for paired basis")
        bases = []
        for matrix in self.cross:
            # torch.svd_lowrank uses a randomized range finder on the cross moment.
            u, values, _ = torch.svd_lowrank(
                matrix, q=min(dim + 32, *matrix.shape), niter=2
            )
            if not torch.isfinite(values).all() or values[dim - 1] <= 0:
                raise ValueError("Degenerate paired features")
            bases.append(u[:, :dim].contiguous().cpu())
        return dict(mean=self.mean.cpu(), basis=torch.stack(bases)), None


@torch.no_grad()
def prepare_pair(student, teacher, fit, budget):
    sides = (student, teacher)
    moments = [
        {
            q: Cross(
                len(side.layers),
                side.model.config.hidden_size,
                other.model.config.hidden_size,
                side.bs,
            )
            for q in side.signals
        }
        for side, other in (sides, sides[::-1])
    ]
    for step, batch in enumerate(microbatches(fit, budget, 32)):
        if step % 100 == 0:
            print("Paired cross moments", step, flush=True)
        rows = [
            capture(side.model, batch, side.device, extras=True)[:2] for side in sides
        ]
        for q in student.signals:
            x, y = [
                torch.stack(
                    [feature(states, i, q, aux) for i in range(len(side.layers))]
                ).to(side.bs)
                for side, (states, aux) in zip(sides, rows)
            ]
            moments[0][q].update(x, y.mean(0))
            moments[1][q].update(y, x.mean(0))
    for side, stats in zip(sides, moments):
        print("Paired SVD + weight signatures", side.device, flush=True)
        side.install({q: stats.pop(q).finish(side.dim) for q in side.signals})
