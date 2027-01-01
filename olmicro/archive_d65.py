"""Archive D62 and D63 finals while preserving both D65 checkpoints."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil

os.environ["DD_SIZE"] = "300m-31250"

from huggingface_hub import HfApi
import datadecide as dd
from archive100 import WEIGHT, clean_verified, publish_export
from archive_d50 import discard_rolling, rolling_exports
from night48 import read

PREFIX = re.compile(r"(flex-d62|balanced-d63-[abcd])-\d{8}-\d{6}$")


def active_training(root):
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (OSError, PermissionError):
            continue
        if "cpt.py" in args and str(root) in args and "torch.distributed" in args:
            return args
    return None


def jobs(root):
    for run in sorted((root / "runs").iterdir()):
        m = PREFIX.fullmatch(run.name)
        if not m or run.is_symlink() or not run.is_dir():
            continue
        final = run / "step_00200"
        if not final.is_dir() or final.is_symlink():
            continue
        if not (
            (final / "checkpoint_complete").is_file()
            or (final / "hf_verified.json").is_file()
        ):
            print("Skipping incomplete", final, flush=True)
            continue
        cfg = read(run / "args.json")
        rows = [
            json.loads(line)
            for line in (run / "metrics.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if (
            cfg["pair"] != dd.LATE_PAIR
            or cfg["steps"] != 200
            or cfg["smoke"]
            or not rows
            or rows[-1]["step"] != 200
        ):
            raise ValueError(f"Unexpected run {run}")
        label = m.group(1).upper().replace("BALANCED-", "").replace("FLEX-", "")
        repo = f"RockTheBoat/DataDecide-300M-OPRD-{label}-200-{run.name[-15:]}"
        card = f"""---
base_model: {dd.LATE_PAIR["model"]}
tags: [experimental, knowledge-distillation, oprd]
---

# DataDecide 300M {label}

Experimental distillation from {dd.LATE_PAIR["student"]["revision"]} to
{dd.LATE_PAIR["teacher"]["revision"]} teacher, 200 steps.
Held-out Dolma NLL {rows[-1]["dolma_nll"]:.7f}.
Training code: https://github.com/adamo1139/OPRD-Link/tree/main/olmicro
"""
        yield run, final, repo, card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-and-clean", action="store_true")
    a = parser.parse_args()
    base = Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
        strict=True
    )
    root = base / "datadecide-300m-31250"
    with (base / ".archive-d65.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active_training(root):
            raise RuntimeError(
                "A DataDecide training process is active. Stop it before cleanup."
            )
        hashes = dd.verified(root)
        assets = {
            "student/" + name: hashes["teacher/" + name]
            for name in ("config.json", "tokenizer.json")
        }
        exports = list(jobs(root))
        print("Completed finals:", len(exports), flush=True)
        for run, final, repo, card in exports:
            protected = run.name.startswith("balanced-d63-a-")
            rollings = list(rolling_exports(final))
            weight = final / WEIGHT
            reclaim = sum(f.stat().st_size for _, files in rollings for f in files)
            if not protected and weight.is_file():
                reclaim += weight.stat().st_size
            print(
                f"{run.name} -> {repo}, reclaim {reclaim / 2**30:.2f} GiB",
                "D65 final preserved" if protected else "",
                flush=True,
            )
            if a.publish_and_clean:
                api = HfApi(token=True)
                verified = publish_export(
                    api, final, repo, card, f"Archive {run.name}", hashes=assets
                )
                if not protected:
                    clean_verified(root, [verified])
                discard_rolling(final)
        print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB", flush=True)
        if not a.publish_and_clean:
            print(
                "Preview only. Use --publish-and-clean to archive and remove.",
                flush=True,
            )


if __name__ == "__main__":
    main()
