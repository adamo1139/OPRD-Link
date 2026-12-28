"""Publish the measured Run15 SFT control and optionally reclaim its two exports."""

import argparse
import json
import shutil
from pathlib import Path

from archive_d26 import discard
from audit_d28 import DIGEST
from publish_checkpoint import FILES
from publish_recovery import ROOT, WEIGHTS, publish, remove_weights

RUN = "run15-sft-pp8-train-20261228-185015"
REPO = "RockTheBoat/poziomka-instruct-Run15-SFT20k"
CARD = """---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
datasets:
- cpral/polskie-sprawy-v8-jakosc50
tags: [moe, sft, experimental]
---

# Poziomka Instruct · Run15 + SFT20k

D28 control. Run15 received one additional epoch of assistant-only SFT
on 20,000 Polish conversations (thinking off, quality >= 50, length <= 2048).
Run15 had already trained on the underlying v8 corpus. No intermediate
distillation was applied. Routers were frozen. AdamW used batch size 64,
five warmup steps and a peak LR of 1e-5 over 313 updates on eight pipeline
stages. Validation loss was 0.60848 on 71,368 supervised tokens from 128 chats.

Three Łodyga evaluations in no-think mode scored 2.54, 2.75 and 2.43
(mean 2.58, turn means 2.87 and 2.28, 91% Polish, no empty turns).
Run15 scored 2.25. Three evaluations of one checkpoint give limited precision.

Review the model code before enabling `trust_remote_code`.
[Training code and data audit](https://github.com/adamo1139/OPRD-Link)
"""


def archive(root, cleanup):
    run = root / RUN
    folder = run / "step_00313"
    receipt = folder / "hf_verified.json"
    if folder.resolve(strict=True) != folder or any(
        (folder / f).is_symlink() for f in (*FILES, "checkpoint_complete", receipt.name)
    ):
        raise ValueError("Unexpected D28 symlink")
    a = json.loads((run / "args.json").read_text())
    base = Path(a["student"])
    if (
        base.name,
        a["objective"],
        a["parallel"],
        a["smoke"],
        a["global_batch_size"],
        a["lr"],
        a["warmup_steps"],
        a["dataset"]["limit"],
        a.get("loss_roles", "assistant"),
    ) != (
        "poziomka_instruct_eksperyment_bieg15_5214.",
        "sft",
        "pp8",
        False,
        64,
        1e-5,
        5,
        2048,
        "assistant",
    ) or any(a["dataset"][k]["sha256"] != DIGEST[k] for k in ("train", "val")):
        raise ValueError("Unexpected D28 recipe or data")
    last = json.loads((run / "metrics.jsonl").read_text().strip().splitlines()[-1])
    if not (last["eval"] and last["step"] == 313 and round(last["loss"], 5) == 0.60848):
        raise ValueError("Unexpected D28 evaluation")
    digest = publish(folder, base, REPO, CARD, True, receipt=receipt)
    if cleanup:
        remove_weights(folder, digest)
        if (folder / WEIGHTS).exists():
            raise RuntimeError("D28 final retained")
        discard(run / "rolling" / "step_00300")
    print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true", required=True)
    p.add_argument("--cleanup", action="store_true")
    archive(ROOT, p.parse_args().cleanup)
