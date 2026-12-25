"""Publish the measured v0.2 checkpoint and optionally reclaim its disk space."""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from publish_recovery import ROOT, WEIGHTS, file_hash, publish, remove_weights, summary

RUN = ROOT / "link-v02-100steps-20261225-161211"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-v02-100"


PAIRED_RUN = ROOT / "link-nopca-100steps-20261225-181619"
PAIRED_REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-NoPCA-100"


def card(run):
    if run == PAIRED_RUN:
        return (
            summary(run)
            .replace("OPRD-Link v0.2 + Top16", "OPRD-Link v0.2 without PCA + Top16")
            .replace(
                "Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.",
                "",
            )
            .replace(
                "## Training diagnostics",
                """## Paired calibration

Starting from Run15, this experiment used 100 updates and 6,400 sampled
responses. No PowerOPD recovery was applied. Each layer's 256-dimensional
basis was fitted by SVD of the centered cross moment with the other model's
depth-averaged features on matched tokens. Pairwise Procrustes rotations,
channel permutations and transport plans were fitted again for hidden states,
attention and FFN outputs. Distances in different bases are not directly comparable.

## Polish conversation evaluation

[Łodyga (MT-Bench PL)](https://github.com/adamo1139/lodyga), three runs per model
with the Poziomka sampler (temperature 0.6, top_p 0.9, min_p 0.05, frequency penalty 0.15).

| Model | Overall | Turn 1 | Turn 2 | Polish |
|---|---:|---:|---:|---:|
| Run15 | 2.25 | 2.46 | 2.03 | 94% |
| v0.2 with PCA | 1.55 | 1.75 | 1.35 | 96% |
| This checkpoint | 1.64 | 1.74 | 1.53 | 95% |

Individual scores were 1.53, 1.72 and 1.65 (SD 0.10). No turns were empty.
The mean was 0.61 below Run15. Three runs give limited precision.

| Writing | Roleplay | Reasoning | Math | Code | Extraction | STEM | Humanities |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.62 | 2.58 | 1.67 | 0.79 | 0.23 | 0.90 | 1.64 | 2.62 |

## Training diagnostics""",
            )
        )
    return (
        summary(run)
        .replace(
            "Conversational quality remains unverified pending [Łodyga](https://github.com/adamo1139/lodyga) evaluation.",
            "",
        )
        .replace(
            "## Training diagnostics",
            """## Polish conversation evaluation before recovery

[Łodyga (MT-Bench PL)](https://github.com/adamo1139/lodyga), three runs using the Poziomka sampler.

| Model | Overall | Turn 1 | Turn 2 | Polish |
|---|---:|---:|---:|---:|
| Run15 | 2.25 | 2.46 | 2.03 | 94% |
| This checkpoint | 1.55 | 1.75 | 1.35 | 96% |

Individual scores were 1.54, 1.59 and 1.53 (SD 0.03). No turns were empty.
Two runs had scores for 79 of 80 questions, each missing both turns of one question.

| Writing | Roleplay | Reasoning | Math | Code | Extraction | STEM | Humanities |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2.50 | 2.53 | 1.22 | 0.94 | 0.27 | 0.92 | 1.55 | 2.43 |

## Training diagnostics""",
        )
    )


def cleanup(run, digest):
    for parent in (run / "rolling", run):
        for step in (25, 50, 75, 100):
            folder = parent / f"step_{step:05d}"
            path = folder / WEIGHTS
            if path.resolve() != path or not path.is_file():
                continue
            if step == 100:
                remove_weights(folder, digest)
            elif (folder / "checkpoint_complete").is_file():
                print("Discarding intermediate weights without upload", path)
                remove_weights(folder, file_hash(path))


def restore(run, repo=REPO):
    receipt = json.loads((run / "hf_verified.json").read_text())
    prefix = f"https://huggingface.co/{repo}/tree/"
    revision = receipt["url"].removeprefix(prefix)
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or receipt["url"] != prefix + revision
    ):
        raise ValueError("Unexpected HF receipt")
    folder = run / "step_00100"
    path = folder / WEIGHTS
    if path.resolve() != path:
        raise ValueError("Unexpected symlink")
    if not path.exists():
        hf_hub_download(repo, WEIGHTS, revision=revision, local_dir=folder)
    if file_hash(path) != receipt["sha256"]:
        raise ValueError("Local weights differ from upload receipt")
    (folder / "checkpoint_complete").touch()
    print("Ready", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--restore", action="store_true")
    parser.add_argument(
        "--nopca", action="store_true", help="Select the paired SVD experiment"
    )
    clean = parser.add_mutually_exclusive_group()
    clean.add_argument("--cleanup", action="store_true")
    clean.add_argument(
        "--drop-rolling",
        action="store_true",
        help="Remove only the verified rolling duplicate of step 100",
    )
    args = parser.parse_args()
    run, repo = (PAIRED_RUN, PAIRED_REPO) if args.nopca else (RUN, REPO)
    if (args.cleanup or args.drop_rolling) and not args.publish:
        parser.error("Cleanup requires --publish")
    if args.restore:
        return restore(run, repo)
    settings = json.loads((run / "args.json").read_text())
    if (settings["objective"], settings["steps"], settings["global_batch_size"]) != (
        "link-v2",
        100,
        64,
    ):
        raise ValueError("Unexpected v0.2 run")
    digest = publish(
        run / "step_00100", Path(settings["student"]), repo, card(run), args.publish
    )
    if args.cleanup:
        cleanup(run, digest)
    elif args.drop_rolling:
        remove_weights(run / "rolling" / "step_00100", digest)


if __name__ == "__main__":
    main()
