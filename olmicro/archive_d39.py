"""Publish the last completed D39 DDP and DiLoCo H64 exports on rigga."""

import argparse
import json
import os
import shutil
from pathlib import Path

from archive100 import HfApi, PAIR, WEIGHT, digest, publish_export
from dolma import DATASET, REV


def select(root, mode, interval):
    for run in sorted((root / "runs").glob(f"offline-rd-{mode}-train-*"), reverse=True):
        if not (run / "args.json").is_file():
            continue
        cfg = json.loads((run / "args.json").read_text())
        if cfg.get("local_steps", 0) != interval:
            continue
        folders = sorted((run / "rolling").glob("step_[0-9][0-9][0-9][0-9][0-9]"))
        if not folders:
            continue
        folder = folders[-1]
        step = int(folder.name[5:])
        if folder.resolve(strict=True) != folder or any(
            (folder / f).is_symlink()
            for f in (WEIGHT, "checkpoint_complete", "hf_verified.json")
        ):
            raise ValueError(f"Unexpected path {folder}")
        if not (folder / "hf_verified.json").is_file() and not (
            (folder / "checkpoint_complete").is_file()
            and (folder / WEIGHT).is_file()
            and (run / "rolling/latest").resolve(strict=True) == folder
        ):
            raise ValueError(f"Incomplete export {folder}")
        if not (
            cfg["pair"] == PAIR
            and cfg["objective"] == "offline_raw_mse_rd_cpt"
            and cfg["offline_rd"]
            and not cfg["smoke"]
            and not cfg.get("bench_steps")
            and cfg["batch"] == 64
            and cfg["length"] == 2048
            and cfg["lr"] == 2e-5
            and cfg["cpt_share"] == 0.1
            and cfg["world_size"] == 8
            and cfg["dataset"]["dataset"] == DATASET
            and cfg["dataset"]["revision"] == REV
            and step > 0
            and step % cfg["rolling_every"] == 0
            and (step % 64 == 0 if interval else step == 900)
        ):
            raise ValueError(f"Unexpected D39 settings or step in {folder}")
        with (run / "metrics.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["step"] == step:
                    break
            else:
                raise ValueError(f"Missing log at step {step}")
        if row["targets"] != step * 64 * 2048 or (
            interval and row.get("outer_step") != step // interval
        ):
            raise ValueError(f"Inconsistent step in {folder}")
        label = "DiLoCo-H64" if interval else "DDP"
        repo = f"RockTheBoat/olmicro-810m-OPRD-D39-{label}-{step}"
        sync = (
            f"Local AdamW with Nesterov synchronization every 64 steps (outer LR {cfg['outer_lr']}, momentum {cfg['outer_momentum']})."
            if interval
            else "DDP averaged gradients at every step."
        )
        evaluation = (
            f"WikiText-2 test NLL at this checkpoint was {row['eval_nll']:.5f}."
            if "eval_nll" in row
            else "No evaluation at this exact step."
        )
        card = f"""---
base_model: allenai/olmicro-810m-base
datasets:
- {DATASET}
tags: [experimental, knowledge-distillation, continued-pretraining]
---

# Olmicro 810M · D39 · {label} · step {step}

Experimental intermediate checkpoint from an interrupted run with degraded
language modeling. The original student had WikiText-2 test NLL 3.22285.
{evaluation}

Student stage1-step0004000, frozen teacher stage1-step0191000.
Training used fixed Dolma 3 prefixes, raw MSE on 15 block outputs and
next-token cross entropy. Target shares of weighted gradient norms before
clipping were 90% and 10%. Batch 64, context 2048, peak LR 2e-5,
{row["targets"]:,} prediction targets on eight GPUs.
{sync}

Review the custom code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link/tree/5e7ebc4/olmicro)
"""
        return folder, repo, card, f"Archive D39 {label} step {step}"
    raise FileNotFoundError(f"No D39 {mode} rolling export")


def archive(api, root):
    jobs = [select(root, "d39", 0), select(root, "diloco", 64)]
    for folder, repo, *_ in jobs:
        print(folder, "->", repo, flush=True)
    verified = [publish_export(api, *job) for job in jobs]
    for weight, sha in verified:
        if (
            weight.is_symlink()
            or weight.resolve() != weight
            or (weight.exists() and digest(weight) != sha)
        ):
            raise ValueError(f"Changed file {weight}")
    for weight, _ in verified:
        folder = weight.parent
        latest = folder.parent / "latest"
        if latest.is_symlink() and latest.resolve() == folder:
            latest.unlink()
        (folder / "checkpoint_complete").unlink(missing_ok=True)
        if weight.exists():
            weight.unlink()
            print("Removed", weight)
    print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-and-clean", action="store_true", required=True)
    parser.parse_args()
    root = Path(
        os.environ.get("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")
    ).resolve(strict=True)
    archive(HfApi(token=True), root)
