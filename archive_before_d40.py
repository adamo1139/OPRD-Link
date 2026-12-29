"""Archive two Poziomka exports and retire the downloaded Cov-200 copy."""

import argparse
import os
import shutil
from pathlib import Path

from publish_recovery import (
    FILES,
    WEIGHTS,
    HfApi,
    file_hash,
    publish,
    remove_weights,
    verify_remote,
)

TARGETS = (
    (
        "link-v05-cov-400-20261228-154824/step_00400",
        "OPRD-Link-v05-cov-400",
        "Continuation of OPRD-Link v0.5 Cov-200 through step 400 with variance and covariance matching plus supervised replay. Mean Łodyga score 2.25 over three runs (turn one 2.67, turn two 1.84).",
    ),
    (
        "run15-poweropd-a10-90steps-20261225-202331/step_00090",
        "Run15-PowerOPD-a10-90",
        "Run15 distilled with sampled-token PowerOPD (alpha 10) for 90 steps. This experiment started directly from Run15.",
    ),
)


def archive(root, base):
    jobs = []
    for path, label, description in TARGETS:
        folder = root / "runs" / path
        if folder.resolve(strict=True) != folder or any(
            (folder / f).is_symlink()
            for f in (*FILES, "checkpoint_complete", "hf_verified.json")
        ):
            raise ValueError(f"Unexpected symlink in {folder}")
        if (
            not (folder / WEIGHTS).exists()
            and not (folder / "hf_verified.json").exists()
        ):
            raise FileNotFoundError(folder / WEIGHTS)
        repo = f"RockTheBoat/poziomka-instruct-{label}"
        card = f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags: [moe, knowledge-distillation, experimental]
---

# Poziomka Instruct · {label}

{description}

Review the included code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""
        jobs.append((folder, repo, card))
    cov = root / "eval-v05/cov"
    weight = cov / WEIGHTS
    if weight.exists() or weight.is_symlink():
        if weight.resolve() != weight:
            raise ValueError(f"Unexpected path {weight}")
    verified = []
    for folder, repo, card in jobs:
        sha = publish(
            folder, base, repo, card, True, receipt=folder / "hf_verified.json"
        )
        verified.append((folder, sha))
    if weight.exists():
        from download_v05 import plan, retry

        api = HfApi()
        folder, _, info, sha, names, _ = retry(lambda: plan(root, "cov", api))
        if folder != cov or WEIGHTS in names:
            raise ValueError("Invalid local Cov-200")
        verify_remote(info, cov, sha, (cov / "README.md").read_text())
        print("Verified Cov-200", info.sha)
        verified.append((cov, sha))
    for folder, sha in verified:
        path = folder / WEIGHTS
        if path.exists() and (path.resolve() != path or file_hash(path) != sha):
            raise ValueError(f"Changed after verification: {path}")
    for folder, sha in verified:
        if folder == cov:
            (cov / ".ready").unlink(missing_ok=True)
            weight.unlink()
            print("Removed", weight)
        else:
            remove_weights(folder, sha)
        if (folder / WEIGHTS).exists():
            raise RuntimeError(f"Retained {folder}")
    print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-and-clean", action="store_true", required=True)
    parser.parse_args()
    root = Path(
        os.environ.get("LINK_ROOT", "/media/nvme_2tb/maked/poziomka_link")
    ).resolve(strict=True)
    assets = Path(
        os.environ.get("LINK_ASSETS", "/media/nvme_2tb/maked/poziomka_oprd_bridge")
    )
    archive(root, assets / "models/poziomka_instruct_eksperyment_bieg15_5214.")
