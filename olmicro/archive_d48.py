"""Publish five final D48 exports and clean weights after verifying the entire set."""

import argparse
import os
from pathlib import Path
from huggingface_hub import HfApi
from archive100 import WEIGHT, clean_verified, publish_export
from night48 import MODES, read
from late import LATE_PAIR

RUN = "night-d48-20261230-024543"


def export(run, mode, summary):
    job = run / mode
    folder = job / "step_00200"
    if folder.resolve(strict=True) != folder or any(
        (folder / name).is_symlink()
        for name in (WEIGHT, "checkpoint_complete", "hf_verified.json")
    ):
        raise ValueError(f"Unexpected path {folder}")
    cfg = read(job / "args.json")
    result = summary[mode]
    if (
        cfg["pair"] != LATE_PAIR
        or cfg["objective"] != "d48_" + mode
        or cfg["steps"] != 200
        or cfg["smoke"]
        or result["step"] != 200
    ):
        raise ValueError(f"Unexpected run {job}")
    card = f"""---
base_model: allenai/olmicro-810m-base
tags: [experimental, knowledge-distillation, oprd]
---

# Olmicro 810M · D48 {mode} · step 200

Experimental distillation from stage1-step0191000 into stage1-step0181000.
Batch {cfg["batch"]}, peak LR {cfg["lr"]:g}. Final held-out Dolma NLL was
{result["nll"]:.5f} versus {summary["references"]["student"]["nll"]:.5f} for the original student.
Lower is better.

Review the custom model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link/tree/ada3116/olmicro)
"""
    return (
        folder,
        f"RockTheBoat/olmicro-810m-OPRD-D48-{mode}-200",
        card,
        f"Archive D48 {mode} step 200",
    )


def archive(api, root):
    run = root / "runs" / RUN
    summary = read(run / "summary.json")
    exports = [export(run, mode, summary) for mode in MODES]
    verified = [publish_export(api, *args) for args in exports]
    clean_verified(root, verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-and-clean", action="store_true", required=True)
    parser.parse_args()
    archive(
        HfApi(token=True),
        Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
            strict=True
        ),
    )
