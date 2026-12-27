"""Publish the three measured D24 exports and optionally remove verified weights."""

import argparse
import json
import shutil
from pathlib import Path

from publish_checkpoint import FILES
from publish_recovery import ROOT, WEIGHTS, publish, remove_weights

RUNS = {
    "var": ("20261227-003519", "2.36", "2.58", "2.15"),
    "corr": ("20261227-003519", "2.27", "2.59", "1.95"),
    "cov": ("20261227-013714", "2.17", "2.28", "2.05"),
}
LOSSES = {
    "var": "matching per-coordinate standard deviations",
    "corr": "matching centered projections by cosine similarity",
    "cov": "matching trace-normalized covariance matrices",
}


def card(term):
    _, score, t1, t2 = RUNS[term]
    return f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags: [moe, knowledge-distillation, oprd-link, experimental]
---

# Poziomka Instruct · OPRD-Link v0.4 · {term} · step 50

Standalone experimental checkpoint from Run15. Each of 50 updates combined
64 on-policy responses with 8 supervised replay conversations. The geometry
objective used White Conditional projections, {LOSSES[term]}.
Block gradient norm targets were 50% geometry and 50% supervised replay.
Routers were frozen. PowerOPD was disabled. Peak learning rate was 5e-6.

Three Łodyga evaluations averaged {score} overall, {t1} on turn one and
{t2} on turn two. Run15 scored 2.25 overall. This comparison does not
isolate the contribution of geometry from supervised replay.

Review the included model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""


def archive(root, cleanup):
    jobs = []
    for term, (stamp, *_) in RUNS.items():
        run = root / f"link-v04-{term}-sft50-{stamp}"
        folder = run / "step_00050"
        receipt = folder / "hf_verified.json"
        if folder.resolve(strict=True) != folder or any(
            (folder / f).is_symlink()
            for f in (*FILES, "checkpoint_complete", receipt.name)
        ):
            raise ValueError(f"Unexpected symlink in {folder}")
        args = json.loads((run / "args.json").read_text())
        if not (
            args["objective"] == "link-v4"
            and args["steps"] == 50
            and args["geometry_only"] == "geo_" + term
            and args["balance_gradients"]
            and args["balance_shares"] == [0.5, 0, 0.5]
            and args["power_weight"] == 0
            and args["global_batch_size"] == 64
            and args["replay_batch"] == 8
            and args["lr"] == 5e-6
            and not args.get("warm_start")
        ):
            raise ValueError(f"Wrong recipe in {run}")
        if not (folder / WEIGHTS).is_file() and not receipt.is_file():
            raise FileNotFoundError(folder / WEIGHTS)
        repo = f"RockTheBoat/poziomka-instruct-OPRD-Link-v04-{term}-50"
        jobs.append((folder, Path(args["student"]), repo, card(term), receipt))
    verified = []
    for folder, base, repo, text, receipt in jobs:
        digest = publish(folder, base, repo, text, True, receipt=receipt)
        verified.append((folder, digest))
    if cleanup:
        for folder, digest in verified:
            remove_weights(folder, digest)
            if (folder / WEIGHTS).exists():
                raise RuntimeError(f"Cleanup failed for {folder}")
    print(f"Free: {shutil.disk_usage(root).free / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--cleanup", action="store_true")
    archive(ROOT, parser.parse_args().cleanup)
