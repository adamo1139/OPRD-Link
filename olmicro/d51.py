"""Repeat D50-A for 200 updates at successively wider checkpoint gaps."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from night48 import GIB, run


def advance(result):
    diff = result["vs_student"]
    return result["step"] == 200 and diff["delta"] < -2 * diff["se"]


def main():
    base = Path(os.environ["OL_ROOT"]).resolve(strict=True)
    for size in ("300m-38750", "300m-31250"):
        if shutil.disk_usage(base).free < 6 * GIB:
            raise RuntimeError("D51 needs 6 GiB free before preparing each pair")
        root = base / ("datadecide-" + size)
        os.environ.update(DD_SIZE=size, OL_ROOT=str(root))
        subprocess.run([sys.executable, "-u", "datadecide.py", str(root)], check=True)
        summary = run(True, d51=True)
        if not advance(summary["channels"]):
            print("Stopping. Step 200 Dolma improvement did not exceed two paired SE.")
            break


if __name__ == "__main__":
    main()
