#!/bin/bash
# OPRD-Link na riggu (8x 3090 Ti): GPU0 SGLang, GPU1 nauczyciel, GPU2-7 trening (FSDP2 lub PP6).
# Shared models/data/venv are read-only; outputs use a separate LINK_ROOT.
set -euo pipefail
# Wymagana konfiguracja rigga 8x3090 Ti: bez SHM, P2P przez topologie SYS.
export NCCL_SHM_DISABLE=1
export NCCL_P2P_LEVEL=SYS
# SGLang disables cuMem internally. The trainer must use the same allocation
# mode for the cross-process weight-update communicator (legacy CUDA IPC).
export NCCL_CUMEM_ENABLE=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=${1:?Use fit or train}
shift
[[ "$MODE" == fit || "$MODE" == train ]] || exit 2
ASSETS=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
LINK_ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
STUDENT=${LINK_STUDENT:-$ASSETS/models/poziomka_instruct_eksperyment_bieg15_5214.}
TEACHER=${LINK_TEACHER:-$ASSETS/models/instruktor-lotnictwa-7B-2-hf}
TRAIN_PROMPTS=${LINK_TRAIN_PROMPTS:-$ASSETS/data/prompts-v8-jakosc50-train-16k.jsonl}
EVAL_PROMPTS=${LINK_EVAL_PROMPTS:-$ASSETS/data/prompts-v8-jakosc50-2k.jsonl}
OUT=${LINK_OUT:-$LINK_ROOT/runs/link-$(date +%Y%m%d-%H%M%S)}
SGLANG_PY=${SGLANG_PY:-$HOME/projects/sglang/bin/python}
PY=${LINK_PY:-$ASSETS/.venv-train/bin/python}
SG_PORT=${LINK_SG_PORT:-30400}
TEACHER_PORT=${LINK_TEACHER_PORT:-30401}
ADAPTER=${LINK_ADAPTER:-$LINK_ROOT/adapter/link.pt}
PARALLEL=${LINK_PARALLEL:-fsdp2}
OBJECTIVE=${LINK_OBJECTIVE:-link}
LINK_ARGS=(--link "$ADAPTER")
TEACHER_ARGS=()
if [[ "$MODE" == train ]]; then
  case "$PARALLEL/$OBJECTIVE" in
    pp6/link-v3|pp6/link-v3-poweropd|pp6/link-v4) TEACHER_ARGS=(--white-conditional) ;;
    pp6/link-v2) TEACHER_ARGS=(--components) ;;
    pp6/poweropd) LINK_ARGS=() ;;
    pp6/link|pp6/link-top16|pp6/link-poweropd|fsdp2/link) ;;
    *) echo "Unsupported LINK_PARALLEL / LINK_OBJECTIVE" >&2; exit 2 ;;
  esac
fi
if [[ "$MODE" == fit ]]; then
  OUT=${LINK_FIT_OUT:-$LINK_ROOT/adapter}
  [[ ! -e "$OUT/link.pt" && ! -e "$OUT/sequences.jsonl" ]] || { echo "Choose a new LINK_FIT_OUT"; exit 1; }
else
  [[ "$OBJECTIVE" == poweropd || -f "$ADAPTER" ]] || { echo "Missing adapter: $ADAPTER"; exit 1; }
fi
SG_CONCURRENCY=${SG_CONCURRENCY:-128}
SG_MEM_FRACTION=${SG_MEM_FRACTION:-0.75}
SG_CONTEXT_LENGTH=${SG_CONTEXT_LENGTH:-4096}
for arg in "$@"; do
  case "$arg" in
    --parallel|--parallel=*|--objective|--objective=*|--student|--student=*|--teacher|--teacher=*|--sglang|--sglang=*|--out|--out=*|--link|--link=*)
      echo "Use LINK_* environment variables for paths, ports and link." >&2
      exit 1 ;;
  esac
done
# SGLang workers can outlive their launcher briefly between runs.
gpu_wait=${LINK_GPU_WAIT_SECONDS:-0}
[[ "$gpu_wait" =~ ^[0-9]+$ ]] || { echo "Invalid LINK_GPU_WAIT_SECONDS" >&2; exit 2; }
deadline=$((SECONDS + 10#$gpu_wait))
first_check=1
while true; do
  GPU_PROCESSES=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  [[ -n "$GPU_PROCESSES" ]] || break
  if (( SECONDS >= deadline )); then
    echo "GPU compute processes still active. Training has not started." >&2
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
    exit 1
  fi
  if (( first_check )); then
    echo "Waiting up to ${gpu_wait}s for GPU processes to exit..."
    first_check=0
  fi
  sleep 2
done
if [[ -n "${CUDA_HOME_SGLANG:-}" ]]; then
  export CUDA_HOME="$CUDA_HOME_SGLANG"
  export PATH="$CUDA_HOME/bin:$PATH"
elif [[ -n "${CUDA_HOME:-}" && ! -d "$CUDA_HOME" ]]; then
  unset CUDA_HOME
fi
if [[ -e "$OUT/args.json" || -e "$OUT/metrics.jsonl" ]]; then
  echo "OUT zawiera poprzedni trening. Wybierz nowy katalog: $OUT" >&2
  exit 1
fi
# Different NCCL versions can stall during bootstrap before the first transfer.
# Reuse the trainer's actual library without installing into either environment.
export LINK_NCCL_LIBRARY
LINK_NCCL_LIBRARY=$("$PY" "$HERE/nccl_runtime.py" --library)
echo "Sprawdzanie wspolnej biblioteki NCCL (trener / SGLang):"
"$PY" "$HERE/nccl_runtime.py" --expect-library "$LINK_NCCL_LIBRARY"
bash "$HERE/with_cuda_libs.sh" "$SGLANG_PY" "$HERE/nccl_runtime.py" \
  --expect-library "$LINK_NCCL_LIBRARY"
"$PY" "$HERE/preflight.py" --student "$STUDENT" --teacher "$TEACHER" \
  --sglang-python "$SGLANG_PY"
"$PY" "$HERE/rig_ports.py" "$MODE" "$SG_PORT" "$TEACHER_PORT"
mkdir -p "$OUT"

SG_PID=
T_PID=
cleanup() {
  local pid deadline=$((SECONDS + 30))
  for pid in $SG_PID $T_PID; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in $SG_PID $T_PID; do
    while kill -0 "$pid" 2>/dev/null; do
      if (( SECONDS >= deadline )); then
        echo "Serwer PID $pid nadal działa po 30 s. Sprawdź go przed kolejną fazą." >&2
        return 1
      fi
      sleep 0.5
    done
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES=0 SGLANG_ENABLE_JIT_DEEPGEMM=0 \
  bash "$HERE/with_cuda_libs.sh" "$SGLANG_PY" -m sglang.launch_server --model-path "$STUDENT" --trust-remote-code \
  --host 127.0.0.1 --port "$SG_PORT" --context-length "$SG_CONTEXT_LENGTH" \
  --mem-fraction-static "$SG_MEM_FRACTION" --dtype bfloat16 \
  --max-running-requests "$SG_CONCURRENCY" --cuda-graph-max-bs "$SG_CONCURRENCY" \
  --chunked-prefill-size 2048 \
  > "$OUT/sglang.log" 2>&1 &
SG_PID=$!
deadline=$((SECONDS + 1800))
until curl -sf -m 2 "http://127.0.0.1:$SG_PORT/v1/models" >/dev/null; do
  kill -0 "$SG_PID" || { tail -n 60 "$OUT/sglang.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "Timeout startu SGLanga"; exit 1; }
  sleep 3
done
if [[ "$MODE" == fit ]]; then
  "$PY" -u "$HERE/fit_link.py" --student "$STUDENT" --teacher "$TEACHER" \
    --prompts "$TRAIN_PROMPTS" --out "$OUT" --sglang "http://127.0.0.1:$SG_PORT" "$@" 2>&1 | tee "$OUT/fit.log"
  exit 0
fi
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$HERE/teacher_server.py" --teacher "$TEACHER" \
  --port "$TEACHER_PORT" "${LINK_ARGS[@]}" "${TEACHER_ARGS[@]}" --batch-tokens "${TEACHER_BATCH_TOKENS:-16384}" > "$OUT/teacher.log" 2>&1 &
T_PID=$!
until curl -sf -m 2 "http://127.0.0.1:$TEACHER_PORT/" >/dev/null; do
  kill -0 "$T_PID" || { tail -n 60 "$OUT/teacher.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "Timeout startu nauczyciela"; exit 1; }
  sleep 3
done
echo "SGLang i nauczyciel gotowi, start treningu $(date)"

# Variable sequence lengths otherwise leave poorly reusable allocator segments.
# Scope this to training only; SGLang retains its own allocator/graph settings.
TRAIN_ALLOC_CONF=${TRAIN_ALLOC_CONF:-backend:native,expandable_segments:True}
echo "Allocator treningu: $TRAIN_ALLOC_CONF"
PYTORCH_ALLOC_CONF="$TRAIN_ALLOC_CONF" PYTORCH_CUDA_ALLOC_CONF="$TRAIN_ALLOC_CONF" \
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 "$PY" -m torch.distributed.run --standalone --nproc-per-node 6 "$HERE/train.py" \
  --student "$STUDENT" --prompts "$TRAIN_PROMPTS" --eval-prompts "$EVAL_PROMPTS" \
  --parallel "$PARALLEL" --objective "$OBJECTIVE" "${LINK_ARGS[@]}" --out "$OUT" --sglang "http://127.0.0.1:$SG_PORT" \
  --teacher "http://127.0.0.1:$TEACHER_PORT" "$@" 2>&1 | tee -a "$OUT/train.log"
