"""One local, time-bounded D48 queue. No checkpoint uploads."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

GIB = 2**30
MODES = ("control", "delta", "direct", "pca", "channels")
OLD = {"flexkd-d40", "delta-d43", "delta-d44", "link-d45", "link-d46"}


def read(path):
    return json.loads(path.read_text())


def clean(root):
    from safetensors import safe_open

    for run in sorted((root / "runs").glob("*-train-*")):
        if (
            run.name.split("-train-")[0] not in OLD
            or run.resolve() != run
            or not (run / "args.json").is_file()
        ):
            continue
        cfg = read(run / "args.json")
        if cfg.get("smoke", True) or not cfg.get("steps"):
            continue
        final = run / f"step_{cfg['steps']:05d}"
        rolling = run / "rolling"
        latest = rolling / "latest"
        if not latest.is_symlink() or rolling.resolve() != rolling:
            continue
        old = latest.resolve()
        if (
            old.parent != rolling
            or not re.fullmatch(r"step_\d{5}", old.name)
            or int(old.name[5:]) >= cfg["steps"]
        ):
            continue
        weight = old / "model.safetensors"
        saved = final / "model.safetensors"
        files = [
            weight,
            saved,
            old / "checkpoint_complete",
            final / "checkpoint_complete",
        ]
        if not all(p.is_file() and p.resolve() == p for p in files):
            continue
        if saved.stat().st_size != weight.stat().st_size or saved.stat().st_size < GIB:
            continue

        def shapes(path):
            with safe_open(path, framework="pt", device="cpu") as f:
                return {k: f.get_slice(k).get_shape() for k in f.keys()}

        if shapes(weight) != shapes(saved):
            continue
        print("Retiring rolling weights", weight, "keeping", saved, flush=True)
        weight.unlink()
        (old / "checkpoint_complete").unlink()
        latest.unlink()


def paired(values, base):
    delta = [a - b for a, b in zip(values, base, strict=True)]
    return dict(
        delta=statistics.mean(delta), se=statistics.stdev(delta) / math.sqrt(len(delta))
    )


def scale(audit, mode):
    if mode == "control":
        return 1.0
    g = audit["0"]["grad"]
    norm = g[mode]["all"]["norm"]
    if not norm > 0 or not math.isfinite(norm):
        raise ValueError(f"Bad gradient for {mode}")
    return min(10.0, 0.5 * g["top16"]["all"]["norm"] / norm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-rolling", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + 28410
    os.environ["D48_STOP"] = str(deadline)
    root = Path(os.environ["OL_ROOT"]).resolve(strict=True)
    out = root / "runs" / time.strftime("night-d48-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out, flush=True)
    if args.clean_rolling:
        clean(root)

    def free():
        return shutil.disk_usage(root).free / GIB

    print("Available GiB", free(), flush=True)
    if free() < 4:
        raise RuntimeError("Less than 4 GiB free")
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
    ]

    def execute(name, entry, *flags):
        cmd = launch + [entry, "--root", str(root), "--out", str(out / name), *flags]
        print(time.ctime(), name, "free GiB", round(free(), 2), flush=True)
        with (out / (name + ".log")).open("w") as log:
            return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode

    if execute("audit", "d47.py", "--audit48"):
        raise RuntimeError(f"Check {out}/audit.log")
    report = read(out / "audit/report.json")
    refs = read(out / "audit/references.json")
    audit = report["mean_per_window"]
    adapter = Path(report["source"]) / "components.pt"
    os.environ["D48_SHA"] = report["adapter_sha256"]
    summary = {
        "references": {
            k: dict(nll=statistics.mean(refs[k]), **paired(refs[k], refs["student"]))
            for k in ("student", "teacher", "merge")
        }
    }
    summary["merge_vs_teacher"] = paired(refs["merge"], refs["teacher"])

    def record(name, row):
        summary[name] = row
        print(name, row, flush=True)
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
        tmp.replace(out / "summary.json")

    record("audit", str(out / "audit/report.json"))
    print(summary["references"], flush=True)
    for mode in MODES:
        if time.monotonic() + 360 > deadline:
            record(mode, dict(skipped="budget"))
            break
        if free() < 4:
            record(mode, dict(skipped="low disk space"))
            break
        if mode != "control" and (
            audit["1"]["loss"][mode] > 1e-6
            or audit["1"]["grad"][mode]["all"]["norm"] > 1e-4
        ):
            record(mode, dict(skipped="teacher fixed point check failed"))
            continue
        weight = scale(audit, mode)
        code = execute(
            mode,
            "cpt.py",
            "--link45",
            "--late-student",
            "--adapter",
            str(adapter),
            "--d48",
            mode,
            "--geometry-weight",
            str(weight),
            "--lr",
            "5e-6",
            "--batch",
            "64",
            "--micro",
            "8",
            "--sequences",
            "12800",
            "--calibration",
            "4096",
            "--eval-every",
            "20",
            "--rolling-every",
            "0",
        )
        folder = out / mode
        if code:
            record(mode, dict(exit_code=code, log=str(out / (mode + ".log"))))
            continue
        cfg = read(folder / "args.json")
        rows = [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
            if '"dolma_nll"' in line
        ]
        windows = [
            json.loads(line)
            for line in (folder / "windows.jsonl").read_text().splitlines()
        ]
        if (
            cfg["dolma_eval_ids"] != refs["ids"]
            or len(rows) != len(windows)
            or not 1 <= rows[-1]["step"] <= 200
            or not (
                folder / f"""step_{rows[-1]["step"]:05d}/checkpoint_complete"""
            ).is_file()
        ):
            raise ValueError("Inconsistent D48 run")
        if mode == "control" and rows[-1]["step"] == 200:
            refs["control"] = windows[-1]
        best = min(rows, key=lambda row: row["dolma_nll"])
        result = dict(
            step=rows[-1]["step"],
            weight=weight,
            nll=rows[-1]["dolma_nll"],
            ppl=rows[-1]["dolma_ppl"],
            best_step=best["step"],
            best_nll=best["dolma_nll"],
        )
        for k in ("student", "teacher", "merge", "control"):
            if k in refs and (k != "control" or rows[-1]["step"] == 200):
                result["vs_" + k] = paired(windows[-1], refs[k])
        record(mode, result)
    print(out / "summary.json", flush=True)
    if any(
        "exit_code" in r or "skipped" in r
        for r in summary.values()
        if isinstance(r, dict)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
