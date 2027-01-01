"""Summarize D64 geometry measurements across student checkpoints."""

import json
from pathlib import Path
import sys
from statistics import mean

folder = Path(sys.argv[1])
reports = {
    name: json.loads((folder / name / "report.json").read_text())
    for name in ("original", "d60", "d63")
}
base = reports["original"]
for name, report in reports.items():
    for key in ("fit_ids", "check_ids", "positions", "dim", "data_sha256", "pair"):
        if report[key] != base[key]:
            raise ValueError(f"{name}: incompatible {key}")
metrics = (
    "shared_teacher_pca_cosine",
    "matched_features_cosine",
    "procrustes_cosine",
    "matched_feature_check_correlation",
)
summary = {}
for name, report in reports.items():
    row = {
        "checkpoint": report["checkpoint"],
        "cka_diagonal": report["diagonal_cka_check"],
        "cka_matched": report["matched_cka_check"],
        "matched_layers": report["matched_teacher_layers_1based"],
    }
    for key in metrics:
        row[key] = mean(layer["diagonal"][key] for layer in report["layers"])
    summary[name] = row
    print(name, row, flush=True)
path = folder / "summary.json"
path.write_text(json.dumps(summary, indent=2, allow_nan=False))
print(path, flush=True)
