"""Publish the last D50 queue and D51/D52 finals before D53."""

import argparse
import os
from pathlib import Path
import re
from huggingface_hub import HfApi
from archive_d50 import archive
from night48 import read
from d48 import ABLATIONS, HIDDEN_ABLATIONS


def jobs(root):
    runs = root / "runs"
    for mode in ("output", "v05", "v05-balanced"):
        prefix = f"white-d50-{mode}-20261230-"
        matches = [
            p
            for p in runs.glob(prefix + "*")
            if re.fullmatch(prefix + r"\d{6}", p.name) and (p / "step_00200").is_dir()
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one completed {mode} job, found {matches}")
        yield matches[0], "D50-" + mode, 200, f"datadecide_white_{mode}_head_norm"
    for series, stamp, modes in (
        ("d51", "20261230-223523", ABLATIONS),
        ("d52", "20261231-000320", HIDDEN_ABLATIONS),
    ):
        summary = read(runs / f"ablation-{series}-{stamp}" / "summary.json")
        for letter, mode in zip("abcdefgh", modes):
            run = Path(summary[mode]["run"])
            if run.parent != runs or not re.fullmatch(
                f"channels-{mode}-{series}-{letter}-" + r"\d{8}-\d{6}", run.name
            ):
                raise ValueError(f"Unexpected {series} run {run}")
            yield (
                run,
                f"{series.upper()}-{letter.upper()}-{mode}",
                50,
                f"{series}_ablation_{mode}",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish-and-clean", action="store_true", required=True)
    p.parse_args()
    base = Path(os.getenv("OL_ROOT", "/media/nvme_2tb/maked/olmicro_oprd")).resolve(
        strict=True
    )
    archive(
        HfApi(token=True), base / "datadecide-300m", select=jobs, revision="62fa848"
    )
