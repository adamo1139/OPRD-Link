"""Publish completed D49 and D50 final exports, discarding local rolling saves."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from huggingface_hub import HfApi
import datadecide as dd
from archive100 import WEIGHT, clean_verified, publish_export
from night48 import MODES, read


def jobs(root):
    runs = root / "runs"
    night = runs / "night-d49-20261230-142029"
    for mode in MODES:
        yield night / mode, "D49-" + mode, 200, "d49_" + mode
    yield (
        runs / "channels-d50-a-20261230-162031",
        "D50-A",
        1000,
        "d50_a_channels_head_norm",
    )
    yield (
        runs / "full-d50-link-20261230-181445",
        "D50-Link",
        200,
        "datadecide_full_link_v02_top16",
    )
    for mode in ("v03", "v04", "v04-var", "v04-cov"):
        prefix = "white-d50-" + mode + "-20261230-"
        matches = [
            p
            for p in runs.glob(prefix + "*")
            if re.fullmatch(prefix + r"\d{6}", p.name) and (p / "step_00200").is_dir()
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous completed runs: {matches}")
        if matches:
            yield matches[0], "D50-" + mode, 200, f"datadecide_white_{mode}_head_norm"


def rolling_exports(final):
    rolling = final.parent / "rolling"
    if rolling.resolve() != rolling:
        raise ValueError(f"Unsafe rolling path {rolling}")
    if not rolling.is_dir():
        return
    for folder in rolling.iterdir():
        if not re.fullmatch(r"step_\d{5}", folder.name) or folder.name >= final.name:
            continue
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Unsafe rolling checkpoint {folder}")
        # Only remove files produced by train.export for DataDecide.
        files = list(folder.iterdir())
        if any(
            f.name
            not in {WEIGHT, "checkpoint_complete", "tokenizer.json", "config.json"}
            or f.is_symlink()
            or not f.is_file()
            for f in files
        ):
            raise ValueError(f"Unexpected rolling contents in {folder}")
        yield folder, files


def discard_rolling(final):
    rolling = final.parent / "rolling"
    latest = rolling / "latest"
    for folder, files in rolling_exports(final):
        if latest.is_symlink() and latest.readlink() == Path(folder.name):
            latest.unlink()
        for f in files:
            f.unlink()
        folder.rmdir()
        print("Removed local rolling checkpoint", folder, flush=True)
    if rolling.is_dir() and not any(rolling.iterdir()):
        rolling.rmdir()


def archive(
    api, root, *, select=jobs, revision="5ed524e", preview=False, timed_run=None
):
    if dd.SIZE != "300m" or root.name != "datadecide-300m":
        raise ValueError("Expected DataDecide 300M")
    hashes = dd.verified(root)
    assets = {
        "student/" + name: hashes["teacher/" + name]
        for name in ("config.json", "tokenizer.json")
    }
    exports = []
    for run, label, steps, objective in select(root):
        folder = run / f"step_{steps:05d}"
        if (
            folder.is_symlink()
            or folder.resolve() != folder
            or any(
                (folder / f).is_symlink()
                for f in (WEIGHT, "checkpoint_complete", "hf_verified.json")
            )
        ):
            raise ValueError(f"Unsafe export {folder}")
        receipt = folder / "hf_verified.json"
        if not (folder / WEIGHT).exists() and not receipt.is_file():
            print("No local final weights", folder)
            continue
        cfg = read(run / "args.json")
        row = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
        if (
            cfg["pair"] != dd.LATE_PAIR
            or cfg["objective"] != objective
            or (
                cfg["steps"] != steps
                and not (
                    run.name == timed_run
                    and cfg["steps"] == 10000
                    and cfg["budget_seconds"] == 28800
                    and row.get("time_limit_reached") is True
                )
            )
            or cfg["smoke"]
            or row["step"] != steps
            or (
                not receipt.is_file() and not (folder / "checkpoint_complete").is_file()
            )
        ):
            raise ValueError(f"Unexpected run {run}")
        card = f"""---
base_model: {dd.LATE_PAIR["model"]}
tags: [experimental, knowledge-distillation, oprd]
---

# DataDecide 300M · {label} · step {steps}

Experimental {objective} run from step42500-seed-default with teacher
step45787-seed-default. Weights converted to the Llama architecture.
Batch {cfg["batch"]}, peak LR {cfg["lr"]:g}. Final held-out Dolma NLL
{row["dolma_nll"]:.7f} versus 2.3606719 for the starting model.

[Training code](https://github.com/adamo1139/OPRD-Link/tree/{revision}/olmicro)
"""
        exports.append(
            (
                folder,
                f"RockTheBoat/DataDecide-300M-OPRD-{label}-{steps}",
                card,
                f"Archive {label} step {steps}",
            )
        )
    print("Final exports", len(exports), flush=True)
    if preview:
        total = 0
        for folder, repo, *_ in exports:
            paths = [folder / WEIGHT]
            for _, files in rolling_exports(folder):
                paths.extend(files)
            size = sum(f.stat().st_size for f in paths if f.is_file())
            print(f"{folder} -> {repo}  {size / 2**30:.2f} GiB")
            total += size
        print(f"Estimated reclaimable: {total / 2**30:.2f} GiB")
        return
    verified = [publish_export(api, *entry, hashes=assets) for entry in exports]
    clean_verified(root, verified)
    for weight, _ in verified:
        discard_rolling(weight.parent)
    print(f"After rolling cleanup: {shutil.disk_usage(root).free / 2**30:.2f} GiB free")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-and-clean", action="store_true", required=True)
    parser.parse_args()
    base = Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
        strict=True
    )
    archive(HfApi(token=True), base / "datadecide-300m")
