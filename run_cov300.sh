#!/bin/bash
# Single independent continuation-length comparison. Keep the final model for eval.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
assets=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
export LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v4
export LINK_ADAPTER="$root/adapter/white-v03.pt"
export LINK_GPU_WAIT_SECONDS=${LINK_GPU_WAIT_SECONDS:-120}
export OMP_NUM_THREADS=2
mkdir -p "$root/runs"
"${LINK_PY:-$assets/.venv-train/bin/python}" -u - "$root" "$assets" <<'PY'
import os
import subprocess
import sys
import time
from pathlib import Path
from queue_v05 import STUDENT, command, checkpoint_budget

root, assets = map(Path, sys.argv[1:])
student = assets / "models" / STUDENT
data = Path(os.environ.get("SFT_DATA", root / "data/d22-v8-jakosc50-off-20k"))
out = root / "runs" / time.strftime("link-v05-cov-300-%Y%m%d-%H%M%S")
for path in (student / "config.json", Path(os.environ["LINK_ADAPTER"]),
             data / "manifest.json", data / "train.jsonl", data / "val.jsonl"):
    if not path.is_file() or not path.stat().st_size:
        sys.exit(f"Missing {path}")
checkpoint_budget(out.parent, student, False)
os.environ.update(LINK_STUDENT=str(student), LINK_OUT=str(out))
print(out)
subprocess.run(command("cov", data, steps=300), check=True)
final = out / "step_00300"
if not (final / "checkpoint_complete").is_file() or not (final / "model.safetensors").stat().st_size:
    sys.exit(f"Incomplete export {final}")
print("Saved", final)
PY
