"""Remove only the four verified v0.5 evaluation weights not needed by Cov-400."""

import argparse
import os
import shutil
from pathlib import Path

from download_v05 import GIB, HfApi, WEIGHTS, plan, retry, verify_remote


def cleanup(root):
    root = root.resolve()
    api = HfApi()
    targets = []
    for mode in ("cov", "spectrum", "corr", "bw", "var"):
        weight = root / "eval-v05" / mode / WEIGHTS
        if not weight.exists() and mode != "cov":
            continue
        folder, _, info, digest, names, _ = retry(lambda: plan(root, mode, api))
        if WEIGHTS in names:
            raise FileNotFoundError(weight)
        verify_remote(info, folder, digest, (folder / "README.md").read_text())
        print("Verified", mode, info.sha, flush=True)
        if mode != "cov":
            targets.append((weight, weight.stat()))
    for weight, checked in targets:
        stat = weight.lstat()
        if (
            weight.resolve() != weight
            or not os.path.samestat(stat, checked)
            or stat.st_mtime_ns != checked.st_mtime_ns
        ):
            raise RuntimeError(f"Changed after verification: {weight}")
        weight.unlink()
        (weight.parent / ".ready").unlink(missing_ok=True)
        print("Removed", weight)
    print(
        f"Kept Cov-200. Free: {shutil.disk_usage(root / 'eval-v05').free / GIB:.2f} GiB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-cov", action="store_true", required=True)
    parser.parse_args()
    cleanup(Path(os.environ.get("LINK_ROOT", "/media/nvme_2tb/maked/poziomka_link")))
