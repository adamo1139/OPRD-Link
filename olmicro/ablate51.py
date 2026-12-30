"""Run D51 A-H independently, reporting paired Dolma differences."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from d48 import ABLATIONS
from night48 import paired, read


def results(run):
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    steps = [r for r in rows if "dolma_nll" in r]
    windows = (run / "windows.jsonl").read_text().splitlines()
    return {r["step"]: (r, json.loads(w)) for r, w in zip(steps, windows, strict=True)}


def main():
    runs = Path(os.environ["OL_ROOT"]) / "datadecide-300m/runs"
    ref = runs / "channels-d50-a-20261230-162031"
    cfg = read(ref / "args.json")
    reference = results(ref)[40][1]
    out = runs / time.strftime("ablation-d51-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out, flush=True)
    summary = {}
    finals = {}
    for letter, mode in zip("abcdefgh", ABLATIONS, strict=True):
        free = shutil.disk_usage(runs).free / 2**30
        print(letter, mode, "free GiB", round(free, 2), flush=True)
        if free < 1.2:
            raise RuntimeError("Insufficient space for next checkpoint")
        pattern = f"channels-{mode}-d51-{letter}-*/args.json"
        previous = set(runs.glob(pattern))
        subprocess.run(["bash", "run.sh", "d51-" + letter], check=True)
        (path,) = set(runs.glob(pattern)) - previous
        run = path.parent
        args = read(path)
        keys = (
            "pair",
            "train_sha256",
            "dolma_eval_ids",
            "seed",
            "batch",
            "micro",
            "prefix",
            "response",
            "lr",
            "warmup_steps",
            "adapter_sha256",
        )
        if (
            any(args[k] != cfg[k] for k in keys)
            or args["channel_ablation"] != mode
            or not (run / "step_00050/checkpoint_complete").is_file()
        ):
            raise ValueError(f"Incompatible run {run}")
        ev = results(run)
        row, end = ev[50]
        item = dict(
            run=str(run),
            dolma_nll=row["dolma_nll"],
            gap_pct=row["dolma_gap_closed_pct"],
            wiki_nll=row["eval_nll"],
            vs_student_50=paired(end, ev[0][1]),
            vs_channels_40=paired(ev[40][1], reference),
            vs_previous_50={k: paired(end, v) for k, v in finals.items()},
        )
        finals[mode] = end
        summary[mode] = item
        temp = out / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2, allow_nan=False))
        temp.replace(out / "summary.json")
        print(mode, item, flush=True)
    print("Dolma NLL at step 50, gap %, delta vs D50-A at step 40, paired SE")
    for mode, item in sorted(summary.items(), key=lambda x: x[1]["dolma_nll"]):
        diff = item["vs_channels_40"]
        print(
            f"{mode:12} {item['dolma_nll']:.7f} {item['gap_pct']:+6.2f} {diff['delta']:+.7f} {diff['se']:.7f}"
        )
    print(out / "summary.json")


if __name__ == "__main__":
    main()
