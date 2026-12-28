#!/bin/bash
# Sequential, final-only D28 ablations. Verify each HF export before removing weights.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
ASSETS=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
PY=${LINK_PY:-$ASSETS/.venv-train/bin/python}
export SFT_MODEL="$ASSETS/models/poziomka_instruct_eksperyment_bieg15_5214."
export SFT_DATA="$ROOT/data/d22-v8-jakosc50-off-20k"
export HF_XET_CACHE="$ROOT/hf-cache/xet"
export OMP_NUM_THREADS=2
cd "$HERE"
"$PY" - "$SFT_DATA" <<'PY'
import json, sys
from pathlib import Path
from audit_d28 import DIGEST
m = json.loads((Path(sys.argv[1]) / "manifest.json").read_text())
if m["limit"] != 2048 or any(m[k]["sha256"] != DIGEST[k] for k in ("train", "val")):
    raise ValueError("Expected the original D28 train and validation files")
PY
if (( $# == 0 )); then set -- user bias; fi
for mode in "$@"; do
    case "$mode" in
      user|bias|sft10k|lr15) ;;
      *) echo "Use user, bias, sft10k, lr15 or no arguments for user + bias"; exit 2 ;;
    esac
done
mkdir -p "$ROOT/runs"
exec 9>"$ROOT/runs/.d30.lock"
flock -n 9 || { echo "D30 already running"; exit 1; }
"$PY" -c 'from huggingface_hub import HfApi; from queue_v05 import retry; retry(HfApi().whoami)'
find_export() {
    exports=()
    for folder in "$ROOT/runs/$SFT_TAG-sft-pp8-train-"*/step_"$step"; do
        if [[ -f "$folder/checkpoint_complete" || -f "$folder/hf_verified.json" ]]; then
            exports+=("$folder")
        elif [[ -e "$folder/model.safetensors" ]]; then
            echo "Inspect incomplete export $folder"
            exit 1
        fi
    done
    if (( ${#exports[@]} > 1 )); then
        echo "Multiple D30 exports, inspect: ${exports[*]}"
        exit 1
    fi
}
for mode in "$@"; do
    export SFT_TAG="run15-d30-$mode"
    extra=()
    lr=1e-5
    roles=assistant
    step=00313
    case "$mode" in
      user) roles=user-assistant ;;
      bias) extra=(--train-routers --router-bias-update-rate 1e-3) ;;
      sft10k) extra=(--max-steps 156); step=00156 ;;
      lr15) lr=1.03e-4 ;;
    esac
    find_export
    if (( ${#exports[@]} )); then
        "$PY" -u archive_d30.py "$mode" "${exports[0]}"
        continue
    fi
    free=$(df -B1 --output=avail "$ROOT" | tail -1)
    if (( free < 11*1024*1024*1024 )); then
        echo "Below 11 GiB free before $mode. Free space and rerun the queue."
        exit 1
    fi
    for attempt in {1..30}; do
        busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        if [[ -z "$busy" ]]; then break; fi
        sleep 2
    done
    if [[ -n "$busy" ]]; then echo "GPU processes still active: $busy"; exit 1; fi
    echo "D30 $mode batch=64 step=$step lr=$lr roles=$roles"
    bash run_sft_pp8.sh train --global-batch-size 64 --lr "$lr" \
      --loss-roles "$roles" --rolling-every 0 "${extra[@]}"
    find_export
    if (( ! ${#exports[@]} )); then echo "Missing final export for $mode"; exit 1; fi
    "$PY" -u archive_d30.py "$mode" "${exports[0]}"
done
df -h "$ROOT"
