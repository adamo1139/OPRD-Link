#!/bin/bash
# New AdamW state on every launch. The input checkpoint remains untouched.
set -euo pipefail
cd "$(dirname "$0")"
export LINK_ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
export LINK_STUDENT=${LINK_STUDENT:-$LINK_ROOT/runs/link-256d-50steps-20261224-190203/step_00050}
export LINK_OUT=${LINK_OUT:-$LINK_ROOT/runs/link50-poweropd-a10-pp6-$(date +%Y%m%d-%H%M%S)}
export LINK_PARALLEL=pp6 LINK_OBJECTIVE=poweropd
export LINK_SG_PORT=${LINK_SG_PORT:-30600} LINK_TEACHER_PORT=${LINK_TEACHER_PORT:-30601}
echo "PowerOPD PP6 student=$LINK_STUDENT out=$LINK_OUT"
df -h "$LINK_ROOT"
exec bash run_rig.sh train --steps 90 --lr 1e-5 --lr-schedule constant --warmup 0.03 \
  --global-batch-size 256 --micro-sequences 8 --micro-tokens 16384 --moe-chunk-tokens 256 \
  --power-alpha 10 --opd-logit-chunk 128 --grad-ckpt --eval-n 200 --eval-every 15 \
  --rolling-save-every 15 --save-every 90 --keep-checkpoints 1 \
  --wandb-project poziomka-opd-repair --wandb-name "$(basename "$LINK_OUT")" "$@"
