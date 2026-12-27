"""Publish the measured D25 exports. Never delete local files."""

import argparse
import json
from pathlib import Path

from publish_checkpoint import FILES
from publish_recovery import ROOT, publish

RUN = "link-v04-var-sft1000-20261227-024654"
RESULTS = {
    500: ("2.21", "2.09–2.29", "2.48", "1.95"),
    1000: ("2.24", "2.09–2.40", "2.48", "2.01"),
}


def card(step, row):
    score, spread, t1, t2 = RESULTS[step]
    return f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags: [moe, knowledge-distillation, oprd-link, experimental]
---

# Poziomka Instruct · OPRD-Link v0.4 · Var · step {step}

Standalone D25 weights from Run15 after {step} updates. Each update combined
64 on-policy responses and 8 supervised replay conversations. Block gradient
norm targets were 50% White Conditional standard deviation matching and 50%
supervised replay. PowerOPD was disabled and routers frozen. The learning
rate reached 1e-5 after five warmup steps.

Three Łodyga evaluations averaged {score} (range {spread}), with turn scores
{t1} and {t2}. Run15 scored 2.25. D24 Var-50 scored 2.36 at a different
learning rate (5e-6), so this comparison cannot isolate training duration.
Fixed-prefix NLL at step {step} was {row["fixed_nll"]:.5f}.

Review the included model code before enabling `trust_remote_code`.
[Training code](https://github.com/adamo1139/OPRD-Link)
"""


def archive(root, enabled):
    run = root / RUN
    if run.resolve(strict=True) != run:
        raise ValueError("Unexpected run symlink")
    args = json.loads((run / "args.json").read_text())
    expected = dict(
        objective="link-v4",
        steps=1000,
        geometry_only="geo_var",
        balance_gradients=True,
        balance_shares=[0.5, 0, 0.5],
        power_weight=0,
        global_batch_size=64,
        replay_batch=8,
        lr=1e-5,
        warmup_steps=5,
        warm_start=False,
    )
    if any(args.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected D25 recipe")
    with (run / "metrics.jsonl").open() as f:
        rows = {r["step"]: r for r in map(json.loads, f) if r.get("eval")}
    jobs = []
    for step in RESULTS:
        folder = run / f"step_{step:05d}"
        receipt = folder / "hf_verified.json"
        if folder.resolve(strict=True) != folder or receipt.is_symlink():
            raise ValueError(f"Unexpected symlink in {folder}")
        for name in (*FILES, "checkpoint_complete"):
            path = folder / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Invalid export file {path}")
        repo = f"RockTheBoat/poziomka-instruct-OPRD-Link-v04-var-{step}"
        jobs.append((folder, repo, card(step, rows[step]), receipt))
    for folder, repo, text, receipt in jobs:
        print(folder, "->", repo, flush=True)
        publish(folder, Path(args["student"]), repo, text, enabled, receipt=receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    archive(ROOT, parser.parse_args().publish)
