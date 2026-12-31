"""Run D51 A-H or D52/D53 A-E independently, reporting paired Dolma differences."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from d48 import ABLATIONS, HIDDEN_ABLATIONS, PCA_ABLATIONS
from night48 import paired, read


def results(run):
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    steps = [r for r in rows if "dolma_nll" in r]
    windows = (run / "windows.jsonl").read_text().splitlines()
    return {r["step"]: (r, json.loads(w)) for r, w in zip(steps, windows, strict=True)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d52", action="store_true")
    parser.add_argument("--d53", action="store_true")
    flags = parser.parse_args()
    hidden = flags.d52
    series, modes, step = (
        ("d52", HIDDEN_ABLATIONS, 50) if hidden else ("d51", ABLATIONS, 40)
    )
    runs = Path(os.environ["OL_ROOT"]) / "datadecide-300m/runs"
    ref = runs / "channels-d50-a-20261230-162031"
    if flags.d53:
        series, modes, step = "d53", PCA_ABLATIONS, 50
        ref = Path(
            read(runs / "ablation-d52-20261231-000320/summary.json")["pca-random"][
                "run"
            ]
        )
    elif hidden:
        ref = Path(
            read(runs / "ablation-d51-20261230-223523/summary.json")["hidden"]["run"]
        )
    cfg = read(ref / "args.json")
    if hidden and cfg["channel_ablation"] != "hidden":
        raise ValueError("Expected D51-A")
    comparison = "vs_hidden_50" if hidden else "vs_channels_40"
    if flags.d53:
        if cfg["channel_ablation"] != "pca-random":
            raise ValueError("Expected D52-D")
        comparison = "vs_d52_d_50"
    reference = results(ref)[step][1]
    out = runs / time.strftime(f"ablation-{series}-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out, flush=True)
    summary = {}
    finals = {}
    for letter, mode in zip("abcdefgh"[: len(modes)], modes, strict=True):
        free = shutil.disk_usage(runs).free / 2**30
        print(letter, mode, "free GiB", round(free, 2), flush=True)
        if free < 1.2:
            raise RuntimeError("Insufficient space for next checkpoint")
        pattern = f"channels-{mode}-{series}-{letter}-*/args.json"
        previous = set(runs.glob(pattern))
        subprocess.run(["bash", "run.sh", series + "-" + letter], check=True)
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
        if (
            mode == "wide1024"
            and (run / "pca.sha256").read_text()
            != (Path(summary["wide512"]["run"]) / "pca.sha256").read_text()
        ):
            raise ValueError("D53 basis changed")
        ev = results(run)
        row, end = ev[50]
        item = dict(
            run=str(run),
            dolma_nll=row["dolma_nll"],
            gap_pct=row["dolma_gap_closed_pct"],
            wiki_nll=row["eval_nll"],
            vs_student_50=paired(end, ev[0][1]),
            vs_previous_50={k: paired(end, v) for k, v in finals.items()},
        )
        item[comparison] = paired(ev[step][1], reference)
        finals[mode] = end
        summary[mode] = item
        temp = out / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2, allow_nan=False))
        temp.replace(out / "summary.json")
        print(mode, item, flush=True)
    print("Dolma NLL at step 50, gap %, delta", comparison, "paired SE")
    for mode, item in sorted(summary.items(), key=lambda x: x[1]["dolma_nll"]):
        diff = item[comparison]
        print(
            f"{mode:12} {item['dolma_nll']:.7f} {item['gap_pct']:+6.2f} {diff['delta']:+.7f} {diff['se']:.7f}"
        )
    print(out / "summary.json")


if __name__ == "__main__":
    main()
