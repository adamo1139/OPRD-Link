"""Publish the collapsed White Conditional PowerOPD checkpoint for research."""

import argparse
import json
from pathlib import Path
from publish_recovery import ROOT, publish, summary

RUN = ROOT / "white-power-1000steps-20261226-022214"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-White-Conditional-PowerOPD-1000"


def card(run):
    settings = json.loads((run / "args.json").read_text())
    if (settings["objective"], settings["steps"], settings["global_batch_size"]) != (
        "link-v3-poweropd",
        1000,
        64,
    ):
        raise ValueError("Unexpected experiment")
    return (
        summary(run)
        .replace(
            "Experimental Polish MoE",
            """> **Research checkpoint with collapsed generation.** Greedy decoding produced
> only newlines in 8 of 12 probes. The remaining four produced punctuation,
> whitespace and replacement characters. At step 1000, 197 of 199 validation
> responses reached the 256-token limit. Lower per-token KL on these sampled
> prefixes does not establish improved quality. Intended for failure analysis
> and recovery experiments.

Experimental Polish MoE""",
        )
        .replace(
            "Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.",
            "The generation probe failed, so the full Łodyga benchmark was skipped.",
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    base = Path(json.loads((RUN / "args.json").read_text())["student"])
    publish(RUN / "step_01000", base, REPO, card(RUN), args.publish)
