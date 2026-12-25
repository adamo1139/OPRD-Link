"""Recalibrate v0.2 on the original Run15 tokens without PCA or generation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from calibration import calibrate
from common import read_jsonl
from geometry import identity, load_link
from probe_components import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    opt = parser.parse_args()
    info = json.loads((opt.adapter / "manifest.json").read_text())
    args = SimpleNamespace(**info["args"])
    rows = read_jsonl(opt.adapter / "sequences.jsonl")
    fit, val = ([r for r in rows if r["split"] == split] for split in ("fit", "val"))
    for split, group in (("fit", fit), ("val", val)):
        if sum(len(r["positions"]) for r in group) != info[split + "_tokens"]:
            raise ValueError("Wrong calibration sample")
    ids = {role: identity(getattr(args, role)) for role in ("student", "teacher")}
    if ids != info["identity"]:
        raise ValueError("Wrong model for cached responses")
    opt.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    print("Paired fit/validation", len(fit), len(val), "dim", args.dim, flush=True)
    s = load(args.student, args.student_device)
    t = load(args.teacher, args.teacher_device)
    signals = ("hidden", "attention", "ffn")
    data, report = calibrate(s, t, fit, val, ids, args, signals=signals, paired=True)
    for q in signals:
        print(q, "held-out weighted cosine", report[q]["weighted_cos"])
    report["source"] = str(opt.adapter.resolve())
    report["args"] = vars(args)
    (opt.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp = opt.out / "components.pt.tmp"
    torch.save(data, tmp)
    for role in ids:
        load_link(tmp, role, "cpu", components=True)
    tmp.rename(opt.out / "components.pt")
    print("Ready", opt.out / "components.pt")


if __name__ == "__main__":
    main()
