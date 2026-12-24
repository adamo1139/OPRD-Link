#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}/smoke-$(date +%Y%m%d-%H%M%S)
export LINK_FIT_OUT="$root/adapter" LINK_OUT="$root/train"
export LINK_ADAPTER="$LINK_FIT_OUT/link.pt"
bash run_rig.sh fit --count 64 --positions 32 --dim 32 --channel 8
bash run_rig.sh train --steps 3 --global-batch-size 256 --micro-sequences 32 \
    --eval-n 8 --eval-every 3 --save-every 3 --rolling-save-every 0 \
    --wandb-project poziomka-oprd-link --wandb-name "$(basename "$root")" \
    --wandb-mode "${WANDB_MODE:-online}"
