"""Cross-check logit scale on disjoint calibration response subsets."""

from statistics import mean
import torch

GRID = (0.75, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0)


@torch.no_grad()
def sweep(student, teacher, labels):
    p = teacher.float().log_softmax(-1)
    prob = p.exp()
    rows = []
    for temp in GRID:
        q = (student.float() / temp).log_softmax(-1)
        mass = q.exp()
        rows.append(
            torch.stack(
                [
                    (prob * (p - q)).sum(-1).mean(),
                    (mass * (q - p)).sum(-1).mean(),
                    -q.gather(1, labels[:, None]).mean(),
                    -(mass * q).sum(-1).mean(),
                    -(prob * p).sum(-1).mean(),
                ]
            )
        )
    return [
        dict(T=t, forward=f, reverse=r, nll=n, entropy=h, teacher_entropy=ht)
        for t, (f, r, n, h, ht) in zip(GRID, torch.stack(rows).tolist())
    ]


def report(records):
    fit = [r for r in records if r["group"] == "cal_val" and r["index"] % 2 == 0]
    test = [r for r in records if r["group"] != "cal_val" or r["index"] % 2]
    print(
        "Temperature fit on even cal_val indices by forward KL. Odd indices for evaluation."
    )
    for model in ["base", "final"]:
        best = min(
            range(len(GRID)), key=lambda i: mean(r[model][i]["forward"] for r in fit)
        )
        print(model, "T*", GRID[best], "fit n", len(fit))
        for group in sorted({r["group"] for r in test}):
            subset = [r[model] for r in test if r["group"] == group]
            for i in dict.fromkeys([GRID.index(1.0), best]):
                print(
                    group,
                    "n",
                    len(subset),
                    *[f"{k}={mean(r[i][k] for r in subset):.4f}" for k in subset[0][i]],
                )
