"""Publish D27 and optionally free its exports and the verified D26 input."""

import argparse
import json
import shutil
from pathlib import Path

import archive_d26 as d26
from publish_checkpoint import FILES
from publish_recovery import ROOT, WEIGHTS, publish, remove_weights

RUN = "simopd150-sft-pp8-train-20261227-223200"
REPO = d26.REPO + "-SFT20k"
CARD = f"""---
language: pl
base_model: {d26.REPO}
tags: [moe, knowledge-distillation, simopd, sft, experimental]
---

# Poziomka Instruct · SimOPD-150 + SFT20k

After SimOPD-150, the model was fine-tuned on 20,000 Polish conversations
(Polskie Sprawy v8, quality 50, nothink). Training used 313 AdamW updates,
eight pipeline stages, batch size 64, five warmup steps and a peak learning
rate of 1e-5. Routers were frozen. Validation loss was 0.60907 on 128 examples.

Three Łodyga runs scored 2.47, 2.58 and 2.44 (mean 2.50). Turn means were
2.72 and 2.27. The Polish language rate was 91% and no turns were empty.
Run15 scored 2.25, SimOPD-150 before recovery scored 1.19 and LINK v03
after the same SFT recipe scored 2.47. The small gap between the recovered
models is within the observed variation. These results do not isolate
the effect of SimOPD from additional supervised training.

Review the included model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""


def archive(link, sim, cleanup):
    run = link / RUN
    final = run / "step_00313"
    parent = sim / d26.RUN / "step_00150"
    args = json.loads((run / "args.json").read_text())
    if (
        Path(args["student"]),
        args["objective"],
        args["parallel"],
        args["smoke"],
        args["global_batch_size"],
        args["lr"],
        args["warmup_steps"],
        args["dataset"]["train"]["count"],
        args["dataset"]["val"]["count"],
    ) != (parent, "sft", "pp8", False, 64, 1e-5, 5, 20000, 128):
        raise ValueError("Unexpected D27 recipe")
    last = json.loads((run / "metrics.jsonl").read_text().strip().splitlines()[-1])
    if not (last["eval"] and last["step"] == 313 and round(last["loss"], 5) == 0.60907):
        raise ValueError("Unexpected D27 evaluation")
    base = Path(json.loads((parent.parent / "args.json").read_text())["student"])
    if base.name != "poziomka_instruct_eksperyment_bieg15_5214.":
        raise ValueError("Unexpected D26 base")
    jobs = [(final, REPO, CARD)]
    if cleanup:
        jobs.append((parent, d26.REPO, d26.CARD))
    verified = []
    for folder, repo, card in jobs:
        receipt = folder / "hf_verified.json"
        if folder.resolve(strict=True) != folder or any(
            (folder / f).is_symlink()
            for f in (*FILES, "checkpoint_complete", receipt.name)
        ):
            raise ValueError(f"Unexpected symlink in {folder}")
        if folder == parent and not receipt.is_file():
            raise ValueError("Missing D26 upload receipt")
        digest = publish(folder, base, repo, card, True, receipt=receipt)
        verified.append((folder, digest))
    if cleanup:
        for folder, digest in verified:
            remove_weights(folder, digest)
            if (folder / WEIGHTS).exists():
                raise RuntimeError(f"Retained {folder}")
        # Unpublished intermediate export, superseded by step 313.
        d26.discard(run / "rolling" / "step_00300")
    print(f"Free: {shutil.disk_usage(link).free / 2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.add_argument("--cleanup", action="store_true")
    archive(ROOT, d26.SIM, parser.parse_args().cleanup)
