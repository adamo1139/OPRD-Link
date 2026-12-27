#!/bin/bash
# Three independent single-phase LINK + SFT comparisons on Run15.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
assets=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
data=${SFT_DATA:-$root/data/d22-v8-jakosc50-off-20k}
export LINK_STUDENT="$assets/models/poziomka_instruct_eksperyment_bieg15_5214."
export LINK_ADAPTER="$root/adapter/white-v03.pt"
export LINK_GPU_WAIT_SECONDS=${LINK_GPU_WAIT_SECONDS:-90}
export LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v4
lr=5e-6
steps=50
rolling=0
save=50
case "${1:-all}" in
  var1000) terms=(var); steps=1000; rolling=50; save=500; lr=7e-6 ;;
  all) terms=(corr var cov) ;;
  corr|var|cov) terms=("$1") ;;
  *) echo "Usage: bash run_geometry.sh [all|corr|var|cov|var1000]" >&2; exit 2 ;;
esac
for f in "$LINK_ADAPTER" "$LINK_STUDENT/config.json" "$data"/{manifest.json,train.jsonl,val.jsonl}; do
  [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
copies=${#terms[@]}
if (( rolling )); then
  # Each rolling write temporarily overlaps its predecessor.
  copies=$((steps / save + 1))
fi
mkdir -p "$root/runs"
"${LINK_PY:-$assets/.venv-train/bin/python}" - "$root/runs" "$LINK_STUDENT" "$copies" <<'PY'
import shutil, sys
from pathlib import Path
out, model, count = sys.argv[1:]
size = sum(p.stat().st_size for p in Path(model).glob("*.safetensors"))
if not size:
    sys.exit("Missing Run15 weights")
need = int(count) * size + 2**30
free = shutil.disk_usage(out).free
print(f"Disk required {need/2**30:.2f} GiB including reserve, available {free/2**30:.2f} GiB")
if free < need:
    sys.exit("Insufficient space for all selected exports")
PY
stamp=$(date +%Y%m%d-%H%M%S)
for term in "${terms[@]}"; do
  export LINK_OUT="$root/runs/link-v04-$term-sft$steps-$stamp"
  echo "$LINK_OUT"
  bash run_rig.sh train --global-batch-size 64 --micro-sequences 4 --micro-tokens 2048 \
    --seed 0 --steps "$steps" --lr "$lr" --warmup-steps 5 --lr-schedule constant --weight-decay 0 --grad-clip 1 \
    --geometry-only "geo_$term" --power-weight 0 --geo-weight 1 --replay-weight 1 \
    --balance-gradients --balance-shares 0.5 0 0.5 --balance-ema 0.8 --balance-interval 1 \
    --replay-dir "$data" --replay-batch 8 --eval-every 25 --eval-n 64 --fixed-nll-factor 3 \
    --rolling-save-every "$rolling" --save-every "$save" --wandb-project poziomka-oprd-link
  printf -v final "%s/step_%05d" "$LINK_OUT" "$steps"
  test -f "$final/checkpoint_complete"
  test -s "$final/model.safetensors"
  echo "Saved $final"
done
