"""D62 paired measurements against the completed prefix of interrupted D60."""

import json
from statistics import mean

from night48 import paired, read


def reference(folder, steps, ids):
    if read(folder / "args.json")["dolma_eval_ids"] != ids:
        raise ValueError("D60 holdout changed")
    result = {}
    with (
        (folder / "metrics.jsonl").open() as metrics,
        (folder / "windows.jsonl").open() as windows,
    ):
        for line in metrics:
            row = json.loads(line)
            if "dolma_nll" not in row:
                continue
            values = json.loads(windows.readline())
            if len(values) != len(ids) or abs(mean(values) - row["dolma_nll"]) > 1e-6:
                raise ValueError(f"D60 window mismatch at {row['step']}")
            result[row["step"]] = (row["eval_nll"], values)
            if row["step"] == steps:
                break
    if set(result) != {0, 1, 5, *range(50, steps + 1, 50)}:
        raise ValueError("Missing D60 reference evaluations")
    return result


def compare(ref, step, wiki, values):
    prev, base = ref[step]
    diff = paired(values, base)
    return dict(
        dolma_minus_d60=diff["delta"],
        dolma_minus_d60_se=diff["se"],
        wiki_minus_d60=wiki - prev,
    )
