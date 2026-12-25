"""Publish the measured v0.2 checkpoint and optionally reclaim its disk space."""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from publish_recovery import ROOT, WEIGHTS, file_hash, publish, remove_weights, summary

RUN = ROOT / "link-v02-100steps-20261225-161211"
REPO = "RockTheBoat/poziomka-instruct-OPRD-Link-v02-100"


def card(run):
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


def restore(run):
    receipt = json.loads((run / "hf_verified.json").read_text())
    prefix = f"https://huggingface.co/{REPO}/tree/"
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
        hf_hub_download(REPO, WEIGHTS, revision=revision, local_dir=folder)
    if file_hash(path) != receipt["sha256"]:
        raise ValueError("Local weights differ from upload receipt")
    (folder / "checkpoint_complete").touch()
    print("Ready", folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--restore", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    if args.cleanup and not args.publish:
        parser.error("--cleanup requires --publish")
    if args.restore:
        return restore(RUN)
    settings = json.loads((RUN / "args.json").read_text())
    if (settings["objective"], settings["steps"], settings["global_batch_size"]) != (
        "link-v2",
        100,
        64,
    ):
        raise ValueError("Unexpected v0.2 run")
    digest = publish(
        RUN / "step_00100", Path(settings["student"]), REPO, card(RUN), args.publish
    )
    if args.cleanup:
        cleanup(RUN, digest)


if __name__ == "__main__":
    main()
