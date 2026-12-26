"""Archive the two measured v0.4 balance runs from rigga."""

import argparse
import json
import shutil
from pathlib import Path

from publish_recovery import ROOT, WEIGHTS, publish, remove_weights
from publish_checkpoint import FILES

BASE = "link-v04-balance200-20261226-193839"
EQUAL = "link-v04-balance250-equal-20261226-223628"
SCORES = {
    100: "Łodyga scores were 1.89, 1.86 and 1.79 (mean 1.85).",
    250: "Łodyga scores were 1.91, 1.87 and 1.89 (mean 1.89).",
}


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
            variant = "equal" if equal else "balance"
            repo = f"RockTheBoat/poziomka-instruct-OPRD-Link-v04-{variant}-{step}"
            yield folder, repo, card(variant, step)


def card(variant, step):
    continuation = ""
    if variant == "equal":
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

# Poziomka Instruct · OPRD-Link v0.4 · {variant} · step {step}

Experimental standalone weights trained from Run15. Initial block gradient
norm targets for LINK, PowerOPD and SFT replay were 85/10/5.
{continuation}
{SCORES.get(step, "Intermediate checkpoint without a reported Łodyga score.")}

Review the included model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""


def archive(root, enabled, cleanup):
    if cleanup and not enabled:
        raise ValueError("Cleanup requires --publish")
    jobs = sorted(discover(root), key=lambda job: job[0].parent.name == "rolling")
    selected = {folder / WEIGHTS for folder, _, _ in jobs}
    for path in sorted(root.glob("link-v04-*/**/model.safetensors")):
        print("Archive" if path in selected else "Keep", path, flush=True)
    if not jobs:
        print("No matching complete checkpoints")
        return
    base = Path(json.loads((root / BASE / "args.json").read_text())["student"])
    for folder, repo, text in jobs:
        print(folder, "->", repo, flush=True)
        digest = publish(
            folder, base, repo, text, enabled, receipt=folder / "hf_verified.json"
        )
        if cleanup:
            remove_weights(folder, digest)
            if (folder / WEIGHTS).exists():
                raise RuntimeError(f"Cleanup failed for {folder}")
            print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    archive(ROOT, args.publish, args.cleanup)
