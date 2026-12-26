#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
ASSETS=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
export LINK_STUDENT="$ASSETS/models/poziomka_instruct_eksperyment_bieg15_5214."
export LINK_ADAPTER="$ROOT/adapter/white-v03.pt"
export LINK_PARALLEL=pp6 LINK_OBJECTIVE=link-v4
DATA=${SFT_DATA:-$ROOT/data/d22-v8-jakosc50-off-20k}
geo=0.02
replay=0.2
steps=200
case "${1:-}" in
  smoke) settings=(--steps 3 --eval-n 16 --no-checkpoints) ;;
  balance-smoke) settings=(--steps 3 --eval-n 16 --no-checkpoints --balance-gradients --balance-interval 2) ;;
  train|warm|geo75|balance75|balance200|balance250|balance250-equal|balance250-cov5)
    if [[ "$1" == geo75 ]]; then
      geo=0.20
      replay=0.01
      steps=75
    fi
    if [[ "$1" == warm ]]; then
      LINK_STUDENT=$(realpath -e "${2:?Pass the previous run directory}/rolling/latest")
      test -f "$LINK_STUDENT/checkpoint_complete" || exit 1
    fi
    settings=(--steps "$steps" --eval-n 64 --rolling-save-every 25 --save-every "$steps"
                   --wandb-project poziomka-oprd-link)
    if [[ "$1" == balance75 || "$1" == balance200 ]]; then
      steps=${1#balance}
      save_every=100
      if [[ "$steps" == 75 ]]; then save_every=75; fi
      settings=(--steps "$steps" --eval-n 64 --rolling-save-every 25 --save-every "$save_every"
                --wandb-project poziomka-oprd-link --balance-gradients)
    fi
    if [[ "$1" == balance250 || "$1" == balance250-cov5 || "$1" == balance250-equal ]]; then
      parent="$ROOT/runs/link-v04-balance200-20261226-193839"
      LINK_STUDENT="$parent/rolling/step_00125"
      test -f "$LINK_STUDENT/checkpoint_complete" && test -s "$LINK_STUDENT/model.safetensors" ||
        { echo "Missing complete step 125 in $LINK_STUDENT" >&2; exit 1; }
      settings=(--steps 250 --eval-n 64 --rolling-save-every 25 --save-every 250
                --wandb-project poziomka-oprd-link --balance-gradients --warm-start
                --balance-ema 0.8 --balance-interval 1)
      if [[ "$1" == balance250-equal ]]; then
        settings+=(--balance-shares 0.50 0.10 0.40 --equal-geometry
                   --fixed-nll-factor 3 --save-on-early-stop)
      elif [[ "$1" == balance250-cov5 ]]; then
        settings+=(--balance-shares 0.50 0.10 0.40 --geo-cov-weight 5
                   --fixed-nll-factor 3 --save-on-early-stop)
      else
        settings+=(--balance-shares 0.70 0.10 0.20)
      fi
    fi
    if [[ "$1" == warm ]]; then settings+=(--warm-start); fi
    "${LINK_PY:-$ASSETS/.venv-train/bin/python}" -c '
import sys
from link_v4 import checkpoint_budget
if not checkpoint_budget(*sys.argv[1:], rolling=True):
    print("Low disk space. Reserving space for final weights only.")
' "$ROOT" "$LINK_STUDENT" ;;
  *) echo "Usage: bash run_v04.sh smoke|train|geo75|balance-smoke|balance75|balance200|balance250|balance250-equal|balance250-cov5|warm RUN_DIR" >&2; exit 2 ;;
esac
if [[ "$1" == balance* ]]; then
  geo=1
  replay=1
fi
for f in "$LINK_ADAPTER" "$LINK_STUDENT/config.json" "$DATA"/{manifest.json,train.jsonl,val.jsonl}; do
  [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
export LINK_OUT="$ROOT/runs/link-v04-$1-$(date +%Y%m%d-%H%M%S)"
echo "$LINK_OUT"
exec bash run_rig.sh train --global-batch-size 64 --micro-sequences 4 --micro-tokens 2048 \
  --lr 5e-6 --warmup-steps 5 --lr-schedule constant --weight-decay 0 --grad-clip 1 \
  --power-alpha 10 --power-weight 1 --geo-weight "$geo" --eval-every 25 \
  --replay-dir "$DATA" --replay-batch 8 --replay-weight "$replay" "${settings[@]}"
