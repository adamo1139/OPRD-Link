"""Archive completed DataDecide D53–D57 finals. Preview by default."""

import argparse
import fcntl
import os
from pathlib import Path
import re

from huggingface_hub import HfApi

from archive_d50 import archive, read

LONG = "link06-d55-long-20261231-035712"


def jobs(root):
    runs = root / "runs"
    specs = {}
    for letter, mode in zip("abce", ("center", "uncentered", "orthogonal", "wide1024")):
        specs[f"channels-{mode}-d53-{letter}"] = (
            f"D53-{letter.upper()}-{mode}",
            50,
            "d53_ablation_" + mode,
        )
    for mode in (
        "d54-diagonal",
        "d54-b",
        "d54-c",
        "d55-c",
        "d55-long",
        "d56-a",
        "d56-b",
        "d56-c",
        "d57-b",
        "d57-channels",
    ):
        steps = (
            5265
            if mode == "d55-long"
            else 50
            if mode.startswith(("d54", "d55"))
            else 200
        )
        variant = "d55-c" if mode == "d55-long" else mode.removeprefix("d54-")
        specs["link06-" + mode] = (mode.upper(), steps, "link06_" + variant)

    for prefix, (label, steps, objective) in specs.items():
        matches = []
        for run in runs.glob(prefix + "-*"):
            if not re.fullmatch(prefix + r"-\d{8}-\d{6}", run.name):
                continue
            if steps == 5265 and run.name != LONG:
                continue
            folder = run / f"step_{steps:05d}"
            if not any(
                (folder / f).is_file()
                for f in ("checkpoint_complete", "hf_verified.json")
            ):
                print("Skipping unfinished run", run)
                continue
            if (
                prefix.startswith("link06-")
                and read(run / "summary.json")["step"] != steps
            ):
                raise ValueError(f"Unexpected summary in {run}")
            matches.append(run)
        if len(matches) > 1:
            raise ValueError(f"Ambiguous completed runs: {matches}")
        if matches:
            yield matches[0], label, steps, objective


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-and-clean", action="store_true")
    publish = parser.parse_args().publish_and_clean
    base = Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
        strict=True
    )
    with (base / ".archive-d57.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive(
            HfApi(token=True) if publish else None,
            base / "datadecide-300m",
            select=jobs,
            revision="dca9246",
            preview=not publish,
            timed_run=LONG,
        )
