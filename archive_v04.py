"""Publish only equal-250 and optionally discard earlier local weights."""

import argparse
import json
import shutil
from pathlib import Path

from geometry import file_hash
from publish_recovery import ROOT, WEIGHTS, publish, remove_weights
from publish_checkpoint import FILES

BASE = "link-v04-balance200-20261226-193839"
EQUAL = "link-v04-balance250-equal-20261226-223628"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-v04-equal-250"


def discover(root):
    for name in (BASE, EQUAL):
        run = root / name
        folders = [*run.glob("step_*"), *run.glob("rolling/step_*")]
        for folder in sorted(folders):
            if not (folder / WEIGHTS).exists():
                continue
            if folder.resolve() != folder or any(
                (folder / f).is_symlink() for f in (*FILES, "checkpoint_complete")
            ):
                raise ValueError(f"Unexpected symlink in {folder}")
            if not (folder / "checkpoint_complete").is_file():
                print("Skipping incomplete export", folder)
                continue
            step = int(folder.name.removeprefix("step_"))
            equal = name == EQUAL
            if folder.name != f"step_{step:05d}" or step not in (
                (150, 175, 200, 225, 250) if equal else (100, 125)
            ):
                print("Outside archive selection", folder)
                continue
            args = json.loads((run / "args.json").read_text())
            if (
                args["objective"] != "link-v4"
                or not args["balance_gradients"]
                or bool(args.get("equal_geometry")) != equal
                or bool(args.get("warm_start")) != equal
                or args["steps"] != (250 if equal else 200)
                or (
                    equal
                    and Path(args["student"]) != root / BASE / "rolling/step_00125"
                )
            ):
                raise ValueError(f"Unexpected recipe in {run}")
            yield folder


def card():
    continuation = """
From step 126 the run restarted AdamW from the step 125 weights and
targeted 50/10/40. Correlation, variance and covariance losses were
rescaled per batch for equal contributions to the geometry loss.
"""
    return f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags: [moe, knowledge-distillation, oprd-link, experimental]
---

# Poziomka Instruct · OPRD-Link v0.4 · equal · step 250

Experimental standalone weights trained from Run15. Initial block gradient
norm targets for LINK, PowerOPD and SFT replay were 85/10/5.
{continuation}
Łodyga scores were 1.91, 1.87 and 1.89 (mean 1.89).

Review the included model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""


def archive(root, enabled, cleanup):
    if cleanup and not enabled:
        raise ValueError("Cleanup requires --publish")
    final = root / EQUAL / "step_00250"
    folders = list(discover(root))
    if final not in folders:
        raise FileNotFoundError(
            f"Missing complete equal-250 export at {final}. No cleanup."
        )
    others = [f for f in folders if f != final]
    print("Upload only", final, "->", REPO, flush=True)
    if cleanup:
        for folder in others:
            print("Discard without upload after verification", folder, flush=True)
    base = Path(json.loads((root / BASE / "args.json").read_text())["student"])
    digest = publish(
        final, base, REPO, card(), enabled, receipt=final / "hf_verified.json"
    )
    if cleanup:
        # Keep the verified original until all intermediate removals succeed.
        for folder in [*others, final]:
            remove_weights(
                folder, digest if folder == final else file_hash(folder / WEIGHTS)
            )
            if (folder / WEIGHTS).exists():
                raise RuntimeError(f"Cleanup failed for {folder}")
            print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-equal-250", required=True, action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    archive(ROOT, args.publish, args.cleanup)
