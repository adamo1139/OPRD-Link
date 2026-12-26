"""Publish D22, then reclaim selected LINK weights up to 50 GiB free."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import HfApi

from publish_recovery import ROOT, WEIGHTS, publish, remove_weights, file_hash
from publish_v03 import REPO as PARENT, RUN as WC
from publish_v02 import PAIRED_RUN, PAIRED_REPO, RUN as V2, REPO as V2_REPO
from publish_recovery import LINK_REPO

SFT = ROOT / "wc1000-sft-pp8-train-20261226-152831"
FAILED = ROOT / "link-v04-train-20261226-172209"
POWER = ROOT / "run15-poweropd-a10-90steps-20261225-202331"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-v03-SFT20k"
BASE = Path(
    "/media/nvme_2tb/maked/poziomka_oprd_bridge/models/poziomka_instruct_eksperyment_bieg15_5214."
)
GIB = 2**30
CARD = f"""---
language: pl
base_model: {PARENT}
tags:
- moe
- knowledge-distillation
- oprd-link
- sft
---

# Poziomka Instruct · OPRD-Link v0.3 + SFT20k

Standalone Polish MoE model. Review the included Bailing code before enabling
`trust_remote_code` and pin the revision.

Run15 underwent 1,000 steps of White Conditional with local PowerOPD.
Generation collapsed during this stage. We restored generation with one
supervised pass over 20,000 Polskie Sprawy v8 conversations (quality ≥50,
thinking off), using PP8, frozen routers, batch size 64 and 313 optimizer
steps. Final validation cross-entropy was 0.61051 on 128 conversations.

Three Łodyga runs scored 2.52, 2.51 and 2.39 (mean 2.47, first turn 2.66,
second turn 2.28). Run15 scored 2.25. These results measure the combined
training procedure and do not isolate the effect of distillation.

[Training code and diagnostics](https://github.com/adamo1139/OPRD-Link)
"""


def enough():
    free = shutil.disk_usage(ROOT).free
    print(f"Free: {free / GIB:.2f} GiB", flush=True)
    return free >= 50 * GIB


def regular(path):
    return path.is_file() and path.resolve() == path


def remote_hash(repo, revision="main"):
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    return next(f.lfs.sha256 for f in info.siblings if f.rfilename == WEIGHTS and f.lfs)


def cleanup(digest):
    final = SFT / "step_00313"
    if enough():
        return
    remove_weights(final, digest)
    if enough():
        return
    # Only the failed pilot and the intermediate D22 export are expendable.
    for folder in (
        FAILED / "rolling" / "step_00025",
        SFT / "rolling" / "step_00300",
        ROOT.parent / "smoke-20261224-164812" / "train" / "step_00003",
    ):
        path = folder / WEIGHTS
        if regular(path):
            remove_weights(folder, file_hash(path))
            if enough():
                return
    for run, step, repo in (
        (WC, 1000, PARENT),
        (PAIRED_RUN, 100, PAIRED_REPO),
        (V2, 100, V2_REPO),
        (POWER, 90, None),
    ):
        step_name = f"step_{step:05d}"
        local = run / step_name / WEIGHTS
        rolling = run / "rolling" / step_name / WEIGHTS
        if regular(rolling) and regular(local):
            remove_weights(rolling.parent, file_hash(local))
            if enough():
                return
        if repo and (regular(local) or regular(rolling)):
            expected = remote_hash(repo)
            for path in (rolling, local):
                if regular(path):
                    remove_weights(path.parent, expected)
                    if enough():
                        return
    # Only the old 256D cache. Keep metadata, adapter and replay data.
    cache = ROOT.parent / "hf-cache" / ("models--" + LINK_REPO.replace("/", "--"))
    if cache.is_dir() and cache.resolve() == cache:
        sha = remote_hash(LINK_REPO)
        blob = cache / "blobs" / sha
        if (
            re.fullmatch("[0-9a-f]{64}", sha)
            and regular(blob)
            and file_hash(blob) == sha
        ):
            for link in cache.glob("snapshots/*/model.safetensors"):
                if (
                    link.is_symlink()
                    and link.parent.resolve() == link.parent
                    and link.resolve() == blob
                ):
                    link.unlink()
            blob.unlink()
            print("Removed cached weights", blob)
            if enough():
                return
    subprocess.run(["du", "-ahx", str(ROOT.parent), "--threshold=1G"], check=False)
    raise SystemExit("Below 50 GiB. Stopped before touching other data.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    if args.cleanup and not args.publish:
        parser.error("Use --publish with --cleanup")
    if (
        args.cleanup
        and subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
    ):
        raise SystemExit("Stop GPU jobs before cleanup")
    settings = json.loads((SFT / "args.json").read_text())
    if (
        settings["smoke"]
        or settings["dataset"]["train"]["count"] != 20000
        or settings["global_batch_size"] != 64
        or Path(settings["student"]) != WC / "step_01000"
    ):
        raise ValueError("Unexpected D22 training run")
    digest = publish(SFT / "step_00313", BASE, REPO, CARD, args.publish)
    if args.cleanup:
        cleanup(digest)


if __name__ == "__main__":
    main()
