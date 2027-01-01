"""Local D48 queue. No checkpoint uploads."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

GIB = 2**30
CHANNEL_RUNS = {
    "d59": ("300m-38750", 1000),
    "d60": ("300m-31250", 3000),
    "d71": ("300m-38750", 2000),
}
MODES = ("delta", "direct", "pca", "channels", "control")


def read(path):
    return json.loads(path.read_text())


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


def live_run(cmd, path):
    """Mirror merged worker output to the terminal and the existing run log."""
    with subprocess.Popen(["tee", str(path)], stdin=subprocess.PIPE) as tee:
        try:
            code = subprocess.run(
                cmd,
                stdout=tee.stdin,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUNBUFFERED="1"),
            ).returncode
        finally:
            tee.stdin.close()
    return code or tee.returncode


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    for name in CHANNEL_RUNS:
        group.add_argument(
            "--" + name, action="store_const", const=name, dest="experiment"
        )
    parser.add_argument("--datadecide", action="store_true")
    parser.add_argument("--reuse-calibration", type=Path)
    args = parser.parse_args()
    experiment = args.experiment
    if experiment:
        size, _ = CHANNEL_RUNS[experiment]
        root = Path(os.environ["OL_ROOT"])
        if (
            args.reuse_calibration
            or args.datadecide
            or os.environ.get("DD_SIZE") != size
            or root.name != "datadecide-" + size
        ):
            parser.error(f"Use bash olmicro/run.sh {experiment} for fresh calibration")
        if shutil.disk_usage(root.parent).free < 6 * GIB:
            raise RuntimeError(
                f"{experiment.upper()} needs 6 GiB free before preparation"
            )
        subprocess.run([sys.executable, "-u", "datadecide.py", str(root)], check=True)
        run(True, experiment=experiment)
        return
    dd = args.datadecide
    if args.reuse_calibration and not dd:
        parser.error("--reuse-calibration requires D49")
    run(dd, args.reuse_calibration)


def run(dd, reuse_calibration=None, *, d51=False, experiment=None):
    steps = CHANNEL_RUNS[experiment][1] if experiment else 200
    single = d51 or bool(experiment)
    name = experiment or ("d51" if d51 else "d49" if dd else "d48")
    root = Path(os.environ["OL_ROOT"]).resolve(strict=True)
    out = root / "runs" / time.strftime(f"night-{name}-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out, flush=True)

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
        return live_run(cmd, out / (name + ".log"))

    audit_flags = []
    if dd:
        if free() < (4 if single else 10):
            raise RuntimeError("Insufficient disk space after preparation")
        calibration = out / "calibration"
        if reuse_calibration:
            calibration = reuse_calibration.resolve(strict=True)
            if (
                calibration.parent.parent != root / "runs"
                or calibration.name != "calibration"
            ):
                raise ValueError(
                    "Select a calibration directory under this D49 model's runs"
                )
            cfg = read(calibration / "args.json")
            if not (
                cfg["datadecide"]
                and cfg["calibrate_only"]
                and cfg["calibration"] == 4096
                and cfg["sequences"] == 12800
                and cfg["world_size"] == 8
                and (calibration / "components.pt").is_file()
                and (calibration / "plans.json").is_file()
            ):
                raise ValueError("Incomplete or incompatible D49 calibration")
            print("Reusing", calibration, flush=True)
        elif execute(
            "calibration",
            "cpt.py",
            "--datadecide",
            "--calibrate-only",
            "--link45",
            "--late-student",
            "--batch",
            "64",
            "--micro",
            "8",
            "--sequences",
            "12800",
            "--calibration",
            "4096",
            "--no-wandb",
        ):
            raise RuntimeError(f"Check {out}/calibration.log")
        audit_flags = ["--calibration-source", str(calibration)]
    if execute("audit", "d47.py", "--audit48", *audit_flags):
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
    if experiment and summary["references"]["teacher"]["delta"] >= 0:
        raise ValueError(f"{experiment.upper()} gap requires a lower teacher NLL")
    finals = {}
    for mode in ("channels",) if single else MODES:
        if free() < 4:
            record(mode, dict(skipped="low disk space"))
            break
        keys = [
            key
            for key in audit["1"]["loss"]
            if key == mode or key.startswith(mode + ".")
        ]
        if mode != "control" and (
            not keys
            or any(
                audit["1"]["loss"][key] > 1e-6
                or audit["1"]["grad"][key]["all"]["norm"] > 1e-4
                for key in keys
            )
        ):
            record(mode, dict(skipped="teacher fixed point check failed"))
            continue
        weight = 1.0 if single else scale(audit, mode)
        code = execute(
            mode,
            "cpt.py",
            "--link45",
            "--late-student",
            *(["--datadecide"] if dd else []),
            *(["--d51"] if single else []),
            *(["--link06", "d57-channels"] if experiment else []),
            "--adapter",
            str(adapter),
            "--d48",
            mode,
            "--geometry-weight",
            str(weight),
            "--lr",
            "2e-5" if d51 else "5e-6",
            "--batch",
            "64",
            "--micro",
            "8",
            "--sequences",
            str(steps * 64),
            "--calibration",
            "4096",
            "--eval-every",
            "50" if experiment else "20",
            "--rolling-every",
            "100" if experiment else "50" if d51 else "0",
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
            or rows[-1]["step"] != steps
            or not (folder / f"step_{steps:05d}/checkpoint_complete").is_file()
        ):
            raise ValueError(f"Inconsistent {name} run")
        finals[mode] = windows[-1]
        best = min(rows, key=lambda row: row["dolma_nll"])
        result = dict(
            step=rows[-1]["step"],
            weight=weight,
            nll=rows[-1]["dolma_nll"],
            ppl=rows[-1]["dolma_ppl"],
            best_step=best["step"],
            best_nll=best["dolma_nll"],
        )
        for k in ("student", "teacher", "merge"):
            result["vs_" + k] = paired(windows[-1], refs[k])
        if experiment:
            result.update(
                gap_pct=rows[-1]["dolma_gap_closed_pct"],
                wiki_delta=rows[-1]["delta_vs_student"],
                best_gap_pct=best["dolma_gap_closed_pct"],
            )
        if mode == "control":
            for variant, values in finals.items():
                if variant != "control":
                    summary[variant]["vs_control"] = paired(values, finals["control"])
                    print(
                        variant,
                        "vs control",
                        summary[variant]["vs_control"],
                        flush=True,
                    )
        record(mode, result)
    print(out / "summary.json", flush=True)
    if any(
        "exit_code" in r or "skipped" in r
        for r in summary.values()
        if isinstance(r, dict)
    ):
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    main()
