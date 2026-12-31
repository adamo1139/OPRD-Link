"""Launch a single Link v0.6 experiment."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from ablate51 import results
from night48 import paired, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["diagonal", "long"])
    parser.add_argument("--anchor-source", type=Path)
    args = parser.parse_args()
    runs = Path(os.environ["OL_ROOT"]) / "datadecide-300m/runs"
    free = shutil.disk_usage(runs).free / 2**30
    print("Available GiB", free, flush=True)
    if free < 4:
        raise RuntimeError("Need 4 GiB for exports and logs")

    def run(mode, *args):
        pattern = f"link06-d54-{mode}-*/summary.json"
        old = set(runs.glob(pattern))
        subprocess.run(["bash", "run.sh", "_d54-" + mode, *args], check=True)
        (path,) = set(runs.glob(pattern)) - old
        return path.parent

    if args.mode == "diagonal":
        if args.anchor_source:
            parser.error("--anchor-source applies only to d54-long")
        print(run("diagonal") / "summary.json")
        return

    pilot = args.anchor_source
    if pilot is None:
        candidates = sorted(runs.glob("link06-d54-diagonal-*/summary.json"))
        if not candidates:
            parser.error("Run d54-diagonal first")
        pilot = candidates[-1].parent
    if (
        read(pilot / "summary.json")["step"] != 50
        or not (pilot / "anchors.pt").is_file()
    ):
        parser.error(f"Incomplete diagonal run: {pilot}")
    print("Using anchors from", pilot, flush=True)
    long = run("long", "--anchor-source", str(pilot))
    summary = read(long / "summary.json")
    ev = results(long)
    summary["diagonal"] = str(pilot)
    if 50 in ev:
        summary["ucka_minus_diagonal_50"] = paired(ev[50][1], results(pilot)[50][1])
        ref = runs / "ablation-d52-20261231-000320/summary.json"
        if ref.is_file():
            d52 = Path(read(ref)["pca-random"]["run"])
            if (d52 / "windows.jsonl").exists() and read(d52 / "args.json")[
                "dolma_eval_ids"
            ] == read(long / "args.json")["dolma_eval_ids"]:
                summary["ucka_minus_d52d_50"] = paired(ev[50][1], results(d52)[50][1])
    (long / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(summary, long / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
