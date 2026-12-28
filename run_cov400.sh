#!/bin/bash
# Continue the published Cov-200 weights for steps 201 through 400. Keep the final model for eval.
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
from queue_v05 import command, checkpoint_budget
from link_v4 import published_step

root, assets = map(Path, sys.argv[1:])
student = root / "eval-v05/cov"
source = root / "runs/link-v05-cov-200"
data = Path(os.environ.get("SFT_DATA", root / "data/d22-v8-jakosc50-off-20k"))
out = root / "runs" / time.strftime("link-v05-cov-400-%Y%m%d-%H%M%S")
for path in (student / "config.json", Path(os.environ["LINK_ADAPTER"]),
             data / "manifest.json", data / "train.jsonl", data / "val.jsonl"):
    if not path.is_file() or not path.stat().st_size:
        sys.exit(f"Missing {path}")
checkpoint_budget(out.parent, student, False)
if published_step(source, student, "cov") != 200:
    sys.exit("Expected Cov-200")
os.environ.update(LINK_STUDENT=str(student), LINK_OUT=str(out))
print(out)
cmd = command("cov", data, steps=400)
subprocess.run(cmd + ["--warm-start", "--published-run", str(source)], check=True)
final = out / "step_00400"
if not (final / "checkpoint_complete").is_file() or not (final / "model.safetensors").stat().st_size:
    sys.exit(f"Incomplete export {final}")
print("Saved", final)
PY
