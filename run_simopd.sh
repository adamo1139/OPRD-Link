#!/bin/bash
# D26. Standalone SimOPD, pinned to the locally tested implementation.
set -euo pipefail
root=${SIMOPD_ROOT:-/media/nvme_2tb/maked/poziomka_simopd}
repo="$root/repo"
rev=daa9c22088758d4e480b32c2a3352a945ca56f5a
case "${1:-}" in
  smoke) steps=3; warmup=0.1; eval_n=8; every=3 ;;
  train) steps=150; warmup=0.03333333333333333; eval_n=64; every=25 ;;
  *) echo "Usage: bash run_simopd.sh smoke|train" >&2; exit 2 ;;
esac
mkdir -p "$root/runs"
if [[ ! -e "$repo" ]]; then
  if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh repo clone adamo1139/simopd "$repo"
  else
    git clone https://github.com/adamo1139/simopd.git "$repo"
  fi
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$rev" || -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]]; then
  echo "Expected clean SimOPD $rev in $repo. Existing checkout left untouched." >&2
  exit 1
fi
assets=${SIMOPD_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
export SIMOPD_STUDENT="$assets/models/poziomka_instruct_eksperyment_bieg15_5214."
export SIMOPD_TEACHER="$assets/models/instruktor-lotnictwa-7B-2-hf"
export SIMOPD_LAST_TOKENS=2000
export SIMOPD_OUT="$root/runs/d26-$1-$(date +%Y%m%d-%H%M%S)"
"${SIMOPD_PY:-$assets/.venv-train/bin/python}" - "$root/runs" "$SIMOPD_STUDENT" <<'PY'
import shutil, sys
from pathlib import Path
size = sum(p.stat().st_size for p in Path(sys.argv[2]).glob("*.safetensors"))
if not size or shutil.disk_usage(sys.argv[1]).free < size + 2**30:
    sys.exit("Check Run15 weights and free space for one export + 1 GiB")
PY
echo "$SIMOPD_OUT"
cd "$repo"
bash run_rig.sh --steps "$steps" --seed 0 --global-batch-size 64 --samples 1 \
  --max-new-tokens 256 --max-seq-len 2048 --micro-sequences 4 --micro-tokens 4096 \
  --moe-chunk-tokens 256 --grad-ckpt --bank-capacity 2048 --similarity-temperature 0.1 \
  --lr 5e-6 --warmup "$warmup" --lr-schedule constant --weight-decay 0 --grad-clip 1 \
  --eval-n "$eval_n" --eval-every "$every" --rolling-save-every 0 --save-every "$steps" \
  --wandb-project poziomka-simopd --wandb-name "$(basename "$SIMOPD_OUT")"
printf -v final "%s/step_%05d" "$SIMOPD_OUT" "$steps"
test -f "$final/checkpoint_complete"
test -s "$final/model.safetensors"
echo "Saved $final"
