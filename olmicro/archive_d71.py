"""Archive completed D66-D70 finals and remove their obsolete rollings."""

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
from archive_d65 import active_training

PATTERN = re.compile(
    r"(balanced-d6[67]|oprd-vanilla-d68|simopd-d69|functional-d70-[ab])-\d{8}-\d{6}$"
)


def jobs(root):
    for run in sorted((root / "runs").iterdir()):
        match = PATTERN.fullmatch(run.name)
        if not match or run.is_symlink() or not run.is_dir():
            continue
        final = run / "step_00200"
        if final.is_symlink() or not final.is_dir():
            continue
        if not any(
            (final / name).is_file()
            for name in ("checkpoint_complete", "hf_verified.json")
        ):
            print("Skipping incomplete", final, flush=True)
            continue
        cfg = json.loads((run / "args.json").read_text())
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
        label = match.group(1).upper()
        repo = f"RockTheBoat/DataDecide-300M-{label}-200-{run.name[-15:]}"
        card = f"""---
base_model: {dd.LATE_PAIR["model"]}
tags: [experimental, knowledge-distillation]
---

# DataDecide 300M {label}

Student checkpoint {dd.LATE_PAIR["student"]["revision"]}, teacher checkpoint
{dd.LATE_PAIR["teacher"]["revision"]}; 200 training steps.
Held-out Dolma NLL: {rows[-1]["dolma_nll"]:.7f}.
Training code: https://github.com/adamo1139/OPRD-Link/tree/main/olmicro
"""
        yield run, final, repo, card


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish-and-clean", action="store_true")
    args = p.parse_args()
    base = Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
        strict=True
    )
    root = (base / "datadecide-300m-31250").resolve(strict=True)
    with (base / ".archive-d71.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active_training(root):
            raise RuntimeError(
                "A training process is active under this root; stop it before cleanup."
            )
        hashes = dd.verified(root)
        assets = {
            "student/" + name: hashes["teacher/" + name]
            for name in ("config.json", "tokenizer.json")
        }
        exports = list(jobs(root))
        print("Completed finals:", len(exports), flush=True)
        api = HfApi(token=True) if args.publish_and_clean else None
        for run, final, repo, card in exports:
            rolling = list(rolling_exports(final))
            size = sum(f.stat().st_size for _, files in rolling for f in files)
            weight = final / WEIGHT
            if weight.is_file():
                size += weight.stat().st_size
            print(f"{run.name} -> {repo}; reclaim {size / 2**30:.2f} GiB", flush=True)
            if api:
                verified = publish_export(
                    api, final, repo, card, f"Archive {run.name}", hashes=assets
                )
                clean_verified(root, [verified])
                discard_rolling(final)
        print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB", flush=True)
        if not args.publish_and_clean:
            print(
                "Preview only. Use --publish-and-clean to archive and remove.",
                flush=True,
            )


if __name__ == "__main__":
    main()
