#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export LINK_ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
export LINK_ASSETS=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
export LINK_PY=${LINK_PY:-$LINK_ASSETS/.venv-train/bin/python}
export LINK_GPU_WAIT_SECONDS=${LINK_GPU_WAIT_SECONDS:-120}
export HF_XET_CACHE="$LINK_ROOT/hf-cache/xet"
export WANDB_SILENT=true
export OMP_NUM_THREADS=2
mkdir -p "$LINK_ROOT/runs"
exec "$LINK_PY" -u queue_v05.py </dev/null
