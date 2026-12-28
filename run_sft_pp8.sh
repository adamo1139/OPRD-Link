#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
ASSETS=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
PY=${LINK_PY:-$ASSETS/.venv-train/bin/python}
MODEL=${SFT_MODEL:-$ROOT/runs/white-power-1000steps-20261226-022214/step_01000}
DATA=${SFT_DATA:-$ROOT/data/d22-v8-jakosc50-off-20k}
MODE=${1:?Use prepare, smoke or train}
shift
test -s "$MODEL/model.safetensors" || { echo "Missing weights in $MODEL"; exit 1; }
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
case "$MODE" in
 prepare)
    SRC="$ASSETS/data/polskie-sprawy-v8-jakosc50/sft.jsonl"
    for path in "$ROOT/data/polskie-sprawy-v8-jakosc50/sft.jsonl" "$ASSETS/polskie-sprawy-v8-jakosc50/sft.jsonl" "$SRC"; do
        if [[ -s "$path" ]]; then SRC="$path"; break; fi
    done
    if [[ -n "${SFT_SOURCE:-}" && ! -s "$SFT_SOURCE" ]]; then echo "Missing SFT_SOURCE"; exit 1; fi
    exec "$PY" -u "$HERE/prepare_sft.py" --student "$MODEL" --source "${SFT_SOURCE:-$SRC}" \
      --exclude "$ASSETS/data/prompts-v8-jakosc50-2k.jsonl" --out "$DATA" "$@";;
 smoke) set -- --smoke --global-batch-size 16 "$@";;
 train) ;;
 *) echo "Use prepare, smoke or train"; exit 1;;
esac
test -s "$DATA/manifest.json" || { echo "Run prepare first"; exit 1; }
export NCCL_SHM_DISABLE=1 NCCL_P2P_LEVEL=SYS NCCL_CUMEM_ENABLE=0
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_ALLOC_CONF"
TAG=wc1000
if [[ "$MODEL" == "$ASSETS/models/poziomka_instruct_eksperyment_bieg15_5214." ]]; then TAG=run15; fi
OUT="$ROOT/runs/${SFT_TAG:-$TAG}-sft-pp8-$MODE-$(date +%Y%m%d-%H%M%S)"
echo "$OUT"
mkdir -p "$ROOT/runs"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$PY" -m torch.distributed.run --standalone --nproc-per-node 8 \
 "$HERE/sft_pp8.py" --student "$MODEL" --data "$DATA" --out "$OUT" "$@" 2>&1 | tee "$OUT.log"
