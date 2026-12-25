"""Publish the measured Link-370 run. Cleanup flags are opt-in and require verification."""

import argparse
import json
from pathlib import Path
from publish_checkpoint import summary
from publish_recovery import ROOT, WEIGHTS, publish, remove_weights
from geometry import file_hash

RUN = ROOT / "link-top16-370steps-20261225-014638"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-Top16-370"
RESULTS = """## Polish conversation evaluation

The model started from Run15. All 370 updates jointly optimized hidden-state
and residual-change alignment with token-level OPD. The geometry adapter
stayed frozen. Inference uses only the exported student.

[Łodyga / MT-Bench PL](https://github.com/adamo1139/lodyga/blob/master/leaderboard.md)
reported **2.13** over three runs (2.04, 2.11, 2.23). Polish responses accounted
for 97% of turns and no turns were empty.

| Model | Overall | Turn 1 | Turn 2 | Reasoning | Math | Code | Roleplay | Humanities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Run15 | 2.25 | 2.46 | 2.03 | 2.05 | 1.72 | 0.95 | 3.52 | 3.20 |
| Link + Top-16 | 2.13 | 2.45 | 1.80 | 1.83 | 0.81 | 0.43 | 3.90 | 3.53 |

Agreement with the teacher improved during training. Average conversational
quality remained below Run15, with the largest declines in math and code.
These scores describe one training run and three evaluation runs.

"""


def card(run):
    return (
        summary(run)
        .replace("· link-top16 ·", "· OPRD-Link 256D + Top-16 OPD ·")
        .replace(
            "Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.",
            "",
        )
        .replace("## Training diagnostics", RESULTS + "## Training diagnostics")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--drop-rolling-350",
        action="store_true",
        help="Discard intermediate step 350 without archiving it",
    )
    parser.add_argument(
        "--drop-final-370",
        action="store_true",
        help="Remove verified step 370 after diagnostics",
    )
    args = parser.parse_args()
    if (args.drop_rolling_350 or args.drop_final_370) and not args.publish:
        parser.error("Cleanup requires --publish")
    settings = json.loads((RUN / "args.json").read_text())
    if (settings["objective"], settings["steps"], settings["top16_weight"]) != (
        "link-top16",
        370,
        1,
    ):
        raise ValueError("Unexpected run")
    folder = RUN / "step_00370"
    digest = publish(folder, Path(settings["student"]), REPO, card(RUN), args.publish)
    if args.drop_rolling_350:
        older = RUN / "rolling" / "step_00350"
        if (older / WEIGHTS).is_file():
            print("Discarding intermediate step 350 without archiving it")
            remove_weights(older, file_hash(older / WEIGHTS))
    if args.drop_final_370:
        remove_weights(folder, digest)


if __name__ == "__main__":
    main()
