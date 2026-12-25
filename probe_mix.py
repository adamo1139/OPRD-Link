"""Rescale pooled D8 gradients for a candidate decoder loss. CPU only."""

import argparse
import json
from pathlib import Path
import math
from statistics import median

TERMS = ("hidden", "attention", "local_ffn", "top16")


def matrix(row):
    ids = [row["labels"].index(q) for q in TERMS]
    p = row["pooled"]
    n = p["norm"]
    return [[n[i] * n[j] * (p["cos"][i][j] or 0.0) for j in ids] for i in ids]


def balanced(rows):
    # Reference each geometric term to Top16 on its own parameter group.
    groups = ("block", "attention", ("mlp", "shared", "routed"))
    weights = []
    for i, group in enumerate(groups):
        labels = (group,) if isinstance(group, str) else group
        ratios = [
            math.sqrt(m[3][3] / m[i][i])
            for key, m in rows.items()
            if key.split("/")[-1] in labels and m[i][i] > 0 and m[3][3] > 0
        ]
        if not ratios:
            raise ValueError(f"No nonzero reference for {TERMS[i]}")
        weights.append(median(ratios))
    return weights


def measure(m, w):
    def norm(x):
        return math.sqrt(
            max(0, sum(x[i] * x[j] * m[i][j] for i in range(4) for j in range(4)))
        )

    geo = norm([*w, 0])
    opd = math.sqrt(m[3][3])
    total = norm([*w, 1])
    dot = sum(w[i] * m[i][3] for i in range(3))
    return [
        geo / opd if opd else None,
        dot / (geo * opd) if geo * opd else None,
        (dot + opd**2) / (total * opd) if total * opd else None,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noise", type=Path)
    parser.add_argument(
        "--weights", type=float, nargs=3, metavar=("H", "A", "LOCAL_FFN")
    )
    args = parser.parse_args()
    rows = {key: matrix(r) for key, r in json.loads(args.noise.read_text()).items()}
    reference = args.weights or balanced(rows)
    for scale in [1.0] if args.weights else [0.1, 0.3, 1.0]:
        w = [x * scale for x in reference]
        print("H, A, local_FFN, Top16", *[f"{v:.5g}" for v in w], 1)
        print("group         geo/OPD cos(geo,OPD) cos(sum,OPD)")
        for key, m in sorted(rows.items()):
            print(
                f"{key:14}", *["—" if v is None else f"{v:.4f}" for v in measure(m, w)]
            )


if __name__ == "__main__":
    main()
