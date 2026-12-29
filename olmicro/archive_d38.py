"""Publish only D38-850, retaining the local export."""

import json
import os
from pathlib import Path

from archive100 import HfApi, PAIR, WEIGHT, publish_export
from dolma import DATASET, REV

REPO = "RockTheBoat/olmicro-810m-OPRD-D38-CPT-850"


def select(root):
    runs = sorted((root / "runs").glob("cpt-d38-train-*"), reverse=True)
    for run in runs:
        if not run.is_dir() or not (run / "args.json").is_file():
            continue
        cfg = json.loads((run / "args.json").read_text())
        if cfg.get("length") != 2048 or cfg.get("smoke"):
            continue
        folder = run / "rolling/step_00850"
        if folder.resolve(strict=True) != folder or any(
            (folder / f).is_symlink()
            for f in (WEIGHT, "checkpoint_complete", "hf_verified.json")
        ):
            raise ValueError("Unexpected checkpoint path")
        if (
            not (folder / "checkpoint_complete").is_file()
            or not (folder / WEIGHT).is_file()
        ):
            raise ValueError("Incomplete D38-850 export")
        if not (
            cfg["pair"] == PAIR
            and cfg["objective"] == "full_cpt"
            and cfg["batch"] == 64
            and cfg["lr"] == 1e-5
            and cfg["dataset"]["dataset"] == DATASET
            and cfg["dataset"]["revision"] == REV
            and cfg["source"].endswith(
                "/teacher-io-d37-train-20261229-022508/step_02130"
            )
        ):
            raise ValueError("Unexpected D38 recipe")
        with (run / "metrics.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                if row["step"] == 850 and row["targets"] == 111411200:
                    return folder
        raise ValueError("Missing step 850 log")
    raise FileNotFoundError("No D38 2048-context run")


CARD = f"""---
base_model: allenai/olmicro-810m-base
datasets:
- {DATASET}
tags: [experimental, knowledge-distillation, continued-pretraining]
---

# Olmicro 810M · D38 · CPT step 850

Experimental intermediate checkpoint. D37 started with stage1-step0004000
blocks and stage1-step0191000 token embeddings, final norm and output head.
It trained for 2130 steps on student continuations using RMS-normalized
representation matching. D38 then updated all weights by next-token cross
entropy on a sample of Ai2's [Dolma 3 Mix 150B](https://huggingface.co/datasets/{DATASET}/tree/{REV}).
This export covers 850 AdamW updates, batch 64, context 2048, peak LR 1e-5,
54,400 sequences and 111,411,200 targets. No evaluation at exactly step 850.

Review the custom code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link/tree/main/olmicro)
"""

if __name__ == "__main__":
    folder = select(
        Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
            strict=True
        )
    )
    print(folder, flush=True)
    publish_export(HfApi(token=True), folder, REPO, CARD, "Archive D38 CPT step 850")
