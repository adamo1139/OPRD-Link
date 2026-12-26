"""Publish only the original static v0.4 pilot at step 100."""

import argparse
import json
from pathlib import Path
from publish_recovery import ROOT, publish, remove_weights, WEIGHTS

REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-v04-100"


def card(run, args):
    if (
        args["objective"],
        args["geo_weight"],
        args["power_weight"],
        args["replay_weight"],
        args["global_batch_size"],
        args["replay_batch"],
        args.get("balance_gradients", False),
        args.get("warm_start", False),
    ) != ("link-v4", 0.02, 1, 0.2, 64, 8, False, False):
        raise ValueError("Expected the static LINK v0.4 pilot")
    with (run / "metrics.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("eval") and row["step"] == 100:
                break
        else:
            raise ValueError("Missing step 100 evaluation")
    text = f"""---
language: pl
base_model: cpral/poziomka_instruct_eksperyment_bieg15_5214
tags:
- moe
- knowledge-distillation
- oprd-link
- experimental
---

# Poziomka Instruct · OPRD-Link v0.4 · step 100

Experimental standalone checkpoint of the static-weight pilot after 100 steps
from Run15. Review the included Bailing code before enabling `trust_remote_code`
and pin the revision.

Each update combined 64 student responses with 8 supervised conversations.
The objective used centered White Conditional geometry (0.02), global
PowerOPD (1.0, alpha 10) and supervised replay (0.2). Routers were frozen.
The peak learning rate was {args["lr"]}.

At step 100 the sampled evaluation had K1 {row["kl_k1"]:.5f},
K3 {row["kl_k3"]:.5f}, truncation {row["truncated"]:.2%} and blank
responses {row["blank_fraction"]:.2%}. Fixed-prefix NLL was {row["fixed_nll"]:.5f}.

[Training code](https://github.com/adamo1139/OPRD-Link)
"""

    return text + EVALUATION


EVALUATION = """
## Łodyga evaluation

Three evaluations of the same checkpoint scored 2.00, 2.40 and 2.42
(mean 2.27, sample SD 0.24). All runs are included. Turn scores were
2.53 and 2.02. The language detector classified 91% of turns as Polish.
There were no empty turns.

| Model | Writing | Roleplay | Reasoning | Math | Code | Extraction | STEM | Humanities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 3.12 | 3.52 | 2.05 | 1.72 | 0.95 | 0.93 | 2.50 | 3.20 |
| v0.4 step 100 | 3.38 | 3.92 | 1.73 | 1.33 | 0.63 | 1.25 | 2.46 | 3.47 |

The overall difference from Run15 (2.25) is small relative to the spread.
The combined training recipe includes SFT replay throughout.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    a = parser.parse_args()
    run = a.run.resolve(strict=True)
    if (
        run.parent != ROOT
        or not run.name.startswith("link-v04-train-")
        or (a.cleanup and not a.publish)
    ):
        parser.error("Expected a v04 train directory. Cleanup requires --publish.")
    args = json.loads((run / "args.json").read_text())
    folder = run / "rolling" / "step_00100"
    if folder.resolve() != folder:
        raise ValueError("Unexpected checkpoint symlink")
    digest = publish(folder, Path(args["student"]), REPO, card(run, args), a.publish)
    if a.cleanup:
        remove_weights(folder, digest)
        if (folder / WEIGHTS).exists():
            raise RuntimeError("Checkpoint cleanup failed")
