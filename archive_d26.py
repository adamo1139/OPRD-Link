"""Publish SimOPD-150, keeping the local SFT input and all logs."""

import argparse
import json
import shutil
from pathlib import Path

from archive_d25 import RUN as D25
from publish_checkpoint import FILES
from publish_recovery import ROOT, WEIGHTS, publish

SIM = ROOT.parents[1] / "poziomka_simopd" / "runs"
RUN = "d26-train-20261227-164441"
REPO = "RockTheBoat/poziomka-instruct-SimOPD-150"
CARD = """---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags: [moe, knowledge-distillation, simopd, experimental]
---

# Poziomka Instruct · SimOPD-150

Experimental D26 checkpoint before recovery. Instruction following degraded
and responses became longer and more repetitive. This release is intended
for research into recovery after distillation.

Run15 was trained for 150 updates with 64 on-policy responses per update,
a paired FIFO bank of 2048 representations, similarity temperature 0.1
and peak learning rate 5e-6. Routers and the output head were frozen.
No supervised replay or PowerOPD was used.

Łodyga nothink at temperature 0.6 scored 1.18, 1.40 and 1.00 (mean 1.19
versus 2.25 for Run15). Each pass had 9–14 looping turns out of 160.
The final training evaluation truncated 68.75% of answers at 256 tokens.

Review the model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/simopd/tree/daa9c22088758d4e480b32c2a3352a945ca56f5a)
"""


def discard(folder):
    weights = folder / WEIGHTS
    if not weights.exists():
        return
    if weights.resolve() != weights or not weights.is_file():
        raise ValueError(f"Unexpected path {weights}")
    weights.unlink()
    (folder / "checkpoint_complete").unlink(missing_ok=True)
    latest = folder.parent / "latest"
    if latest.is_symlink() and latest.resolve() == folder:
        latest.unlink()
    print("Removed", weights)


def archive(sim, link, cleanup):
    run = sim / RUN
    folder = run / "step_00150"
    receipt = folder / "hf_verified.json"
    if folder.resolve(strict=True) != folder or receipt.is_symlink():
        raise ValueError("Unexpected D26 path")
    for name in (*FILES, "checkpoint_complete"):
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or linked file {path}")
    args = json.loads((run / "args.json").read_text())
    base = Path(args["student"])
    if (
        args["steps"],
        args["global_batch_size"],
        args["bank_capacity"],
        args["similarity_temperature"],
        args["lr"],
        base.name,
    ) != (150, 64, 2048, 0.1, 5e-6, "poziomka_instruct_eksperyment_bieg15_5214."):
        raise ValueError("Unexpected D26 recipe")
    publish(folder, base, REPO, CARD, True, receipt=receipt)
    if cleanup:
        for smoke in sim.glob("d26-smoke-????????-??????"):
            if smoke.is_symlink() or not (smoke / "args.json").is_file():
                continue
            cfg = json.loads((smoke / "args.json").read_text())
            if cfg.get("steps") == 3 and cfg.get("student") == str(base):
                discard(smoke / "step_00003")
        discard(link / D25 / "rolling" / "step_00950")
    print("Kept for SFT", folder)
    print(f"Free: {shutil.disk_usage(sim).free / 2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--cleanup", action="store_true")
    archive(SIM, ROOT, parser.parse_args().cleanup)
