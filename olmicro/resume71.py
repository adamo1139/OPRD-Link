"""Restart the latest complete D71 rolling checkpoint with a fresh optimizer."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

from night48 import live_run


def candidates(root, extend=False):
    runs = root / "runs"
    folders = list(runs.glob("night-d71-*/channels")) + list(runs.glob("d71-resume-*"))
    if extend:
        folders += list(runs.glob("d71-extend-*"))
    for folder in folders:
        if folder.is_symlink() or not (folder / "args.json").is_file():
            continue
        checkpoints = list((folder / "rolling").glob("step_*"))
        if extend:
            checkpoints += [folder / "step_02000"]
        for checkpoint in checkpoints:
            if checkpoint.is_symlink() or not re.fullmatch(
                r"step_\d{5}", checkpoint.name
            ):
                continue
            step = int(checkpoint.name[5:])
            if (
                ((0 < step < 2000) if not extend else (2000 <= step < 10000))
                and step % 100 == 0
                and all(
                    (checkpoint / name).is_file()
                    for name in ("checkpoint_complete", "model.safetensors")
                )
            ):
                yield checkpoint, step


def origin_run(folder):
    seen = set()
    while True:
        if folder in seen:
            raise ValueError("Cyclic resume history")
        seen.add(folder)
        cfg = json.loads((folder / "args.json").read_text())
        prior = cfg.get("resume_d71")
        if not prior:
            if (
                not re.fullmatch(r"night-d71-\d{8}-\d{6}", folder.parent.name)
                or folder.name != "channels"
            ):
                raise ValueError(f"Not an original D71 run: {folder}")
            return folder.parent
        parent = Path(prior).resolve(strict=True).parent
        folder = parent.parent if parent.name == "rolling" else parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Optional explicit rolling checkpoint"
    )
    parser.add_argument(
        "--extend", action="store_true", help="Continue D71 through step 10000"
    )
    args = parser.parse_args()
    root = Path(os.environ["OL_ROOT"]).resolve(strict=True)
    if root.name != "datadecide-300m-38750":
        parser.error("Use bash olmicro/run.sh d71-resume")
    available = list(candidates(root, extend=args.extend))
    if args.checkpoint:
        chosen = args.checkpoint.resolve(strict=True)
        available = [
            (path, step) for path, step in available if path.resolve() == chosen
        ]
    if not available:
        raise SystemExit("No complete D71 rolling checkpoint found")
    checkpoint, step = max(available, key=lambda x: (x[0].stat().st_mtime_ns, x[1]))
    parent = checkpoint.parent
    folder = parent.parent if parent.name == "rolling" else parent
    original = origin_run(folder)
    audit = json.loads((original / "audit/report.json").read_text())
    cfg = json.loads((folder / "args.json").read_text())
    if cfg["steps"] not in (2000, 10000) or cfg["objective"] != "link06_d57-channels":
        raise ValueError("Unexpected D71 training configuration")
    rows = [
        json.loads(x)
        for x in (folder / "metrics.jsonl").read_text().splitlines()
        if x.strip()
    ]
    matches = [r for r in rows if r.get("step") == step and "targets" in r]
    if not matches:
        raise ValueError(f"No training metrics at checkpoint step {step}")
    targets = matches[-1]["targets"]
    seen = matches[-1]["sequences"]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6").split(",")
    if len(devices) != 7 or len(set(devices)) != 7:
        raise ValueError("D71 restart requires seven distinct visible GPUs")
    batch = 56
    end = 10000 if args.extend else 2000
    total = seen + (end - step) * batch
    adapter = Path(audit["source"]) / "components.pt"
    if not adapter.is_file():
        raise ValueError(f"Original calibration missing: {adapter}")
    out = (
        root
        / "runs"
        / time.strftime(
            ("d71-extend-" if args.extend else "d71-resume-") + "%Y%m%d-%H%M%S"
        )
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=7",
        "cpt.py",
        "--root",
        str(root),
        "--out",
        str(out),
        "--datadecide",
        "--late-student",
        "--link45",
        "--d51",
        "--link06",
        "d57-channels",
        "--adapter",
        str(adapter),
        "--d48",
        "channels",
        "--geometry-weight",
        "1",
        "--lr",
        "5e-6",
        "--batch",
        str(batch),
        "--micro",
        "8",
        "--sequences",
        str(total),
        "--calibration",
        "4096",
        "--eval-every",
        "50",
        "--rolling-every",
        "100",
        "--resume-d71",
        str(checkpoint),
        "--resume-step",
        str(step),
        "--resume-end",
        str(end),
        "--resume-targets",
        str(targets),
        "--resume-sequences",
        str(seen),
    ]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    os.environ["D48_SHA"] = audit["adapter_sha256"]
    print(f"Resuming {checkpoint} at step {step}; output {out}", flush=True)
    print(
        f"GPUs {devices}, batch {batch}, already processed {seen} sequences", flush=True
    )
    print(
        "Fresh optimizer and RNG; 20-step LR warmup. Original checkpoint remains untouched.",
        flush=True,
    )
    code = live_run(cmd, Path(str(out) + ".log"))
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
