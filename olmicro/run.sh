#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=${OL_ROOT:-/media/nvme_2tb/maked/olmicro_oprd}
BASE=${BASE_TRAIN_PY:-/media/nvme_2tb/maked/zakrecona_sroka/trainer/.venv-train/bin/python}
V="$ROOT/.venv"
PY="$V/bin/python"
mkdir -p "$ROOT/runs"
export PYTHONUNBUFFERED=1
export HF_HOME="$ROOT/hf" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="$ROOT/triton" UV_CACHE_DIR="$ROOT/uv"
export NCCL_SHM_DISABLE=1 NCCL_P2P_LEVEL=SYS NCCL_CUMEM_ENABLE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
variant=vanilla
entry=train.py
mode=${1:-help}
shift || true
export DD_SIZE=300m
case "$mode" in
 d49-530m|d49-530m-prepare) export DD_SIZE=530m; mode=${mode/-530m/};;
esac
case "$mode" in
 prepare)
    if [[ ! -x "$PY" ]]; then uv venv --python "$BASE" "$V"; fi
    uv pip install --python "$PY" --no-cache 'transformers==5.12.1' 'pyarrow==20.0.0' 'numpy==1.26.4' einops ninja packaging
    uv pip install --python "$PY" --no-cache --no-deps 'fla-core==0.5.2' 'flash-linear-attention==0.5.2'
    site=$("$PY" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
    "$BASE" -c 'import sysconfig;print(sysconfig.get_path("purelib"))' > "$site/rigga_torch.pth"
    "$PY" -c 'import torch, transformers, wandb, pyarrow.parquet, numpy; print(torch.__version__, transformers.__version__, pyarrow.__version__, numpy.__version__)'
    exec "$PY" -u prepare.py "$ROOT";;
 d43-audit|d44-audit) set -- --experiment "${mode%-audit}" "$@"; entry=audit_grad.py; variant=grad;;
 d49-prepare)
    exec "$PY" -u datadecide.py "$ROOT/datadecide-${DD_SIZE}";;
 d58|d57-b|d57-channels|d57|d56-b|d56-c|d56-bc)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.link06.lock" "$PY" -u queue06.py "$mode";;
 d56|d56-a)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.link06.lock" "$PY" -u queue06.py d56-a;;
 d55-long)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.link06.lock" "$PY" -u queue06.py d55-long "$@";;
 d55|d55-c)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.link06.lock" "$PY" -u queue06.py d55-c "$@";;
 d54|v06|d54-diagonal|d54-b|d54-c|d54-bc|d54-long)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    if [[ "$mode" == d54 || "$mode" == v06 ]]; then mode=d54-diagonal; fi
    exec flock -n "$ROOT/.link06.lock" "$PY" -u queue06.py "${mode#d54-}" "$@";;
 _d58|_d57-b|_d57-channels|_d56-a|_d56-b|_d56-c|_d55-long|_d55-c|_d54-diagonal|_d54-b|_d54-c|_d54-long)
    mode="${mode#_}"
    ROOT="$ROOT/datadecide-300m"
    entry=cpt.py
    variant=link06
    link_lr=2e-5
    if [[ "$mode" == d58 ]]; then
        link_lr=5e-6
        set -- --link06 d57-channels --sequences 320000 --rolling-every 100 --eval-every 50
    elif [[ "$mode" == d56-* || "$mode" == d57-* ]]; then
        set -- --link06 "$mode" --sequences 12800 --rolling-every 100 --eval-every 50 "$@"
    elif [[ "$mode" == d55-long ]]; then
        set -- --link06 d55-c --sequences 640000 --budget-seconds 28800 --rolling-every 100 --eval-every 50 "$@"
    elif [[ "$mode" != d54-long ]]; then
        set -- --link06 "${mode#d54-}" --sequences 3200 --rolling-every 0 --eval-every 10 "$@"
    else
        set -- --link06 ucka --sequences 640000 --budget-seconds 28800 --rolling-every 100 --eval-every 50 "$@"
    fi
    set -- --datadecide --late-student --link45 --d48 channels "$@" \
        --d50-a "$ROOT/runs/night-d49-20261230-142029" --calibration 4096 \
        --batch 64 --micro 8 --lr "$link_lr" --seed 221;;
 d53|d53-ablation)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.d53-ablation.lock" "$PY" -u ablate51.py --d53;;
 d52|d52-ablation)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.d52-ablation.lock" "$PY" -u ablate51.py --d52;;
 d51-ablation)
    export OL_ROOT="$ROOT" HF_HUB_OFFLINE=1
    exec flock -n "$ROOT/.d51-ablation.lock" "$PY" -u ablate51.py;;
 d51-[a-h]|d52-[a-e]|d53-[a-e])
    ROOT="$ROOT/datadecide-300m"
    entry=cpt.py
    declare -A modes=([a]=hidden [b]=attention [c]=ffn [d]=delta [e]=global [f]=local [g]=procrustes [h]=random)
    if [[ "$mode" == d53-* ]]; then
        modes=([a]=center [b]=uncentered [c]=orthogonal [d]=wide512 [e]=wide1024)
    elif [[ "$mode" == d52-* ]]; then
        modes=([a]=native-contiguous [b]=native-random-local [c]=native-random [d]=pca-random [e]=pca-local)
    fi
    variant="channels-${modes[${mode#*-}]}"
    set -- --datadecide --late-student --link45 --d48 channels --channel-ablation "${variant#channels-}" \
        --d50-a "$ROOT/runs/night-d49-20261230-142029" --sequences 3200 --calibration 4096 \
        --batch 64 --micro 8 --lr 2e-5 --seed 221 --eval-every 10 --rolling-every 0;;
 d70-a|d70-b)
    export DD_SIZE=300m-31250
    ROOT="$ROOT/datadecide-$DD_SIZE"
    entry=cpt.py
    variant=functional
    objective=delta
    if [[ "$mode" == d70-b ]]; then objective=state; fi
    set -- --datadecide --late-student --link45 --functional70 "$objective" \
        --batch 64 --micro 8 --sequences 12800 --prefix 128 --response 256 \
        --seed 221 --lr 5e-6 --calibration 4096 --eval-every 50 --rolling-every 100;;
 d69)
    export DD_SIZE=300m-31250
    ROOT="$ROOT/datadecide-$DD_SIZE"
    entry=cpt.py
    variant=simopd
    set -- --datadecide --late-student --link45 --simopd \
        --batch 64 --micro 8 --sequences 12800 --prefix 128 --response 256 \
        --seed 221 --lr 5e-6 --calibration 4096 --eval-every 50 --rolling-every 100;;
 d68)
    export DD_SIZE=300m-31250
    ROOT="$ROOT/datadecide-$DD_SIZE"
    entry=cpt.py
    variant=oprd-vanilla
    set -- --datadecide --late-student --link45 --raw-oprd \
        --batch 64 --micro 8 --sequences 12800 --prefix 128 --response 256 \
        --seed 221 --lr 5e-6 --calibration 4096 --eval-every 50 --rolling-every 100;;
 d63-bcd)
    for trial in d63-b d63-c d63-d; do
        echo "Starting $trial"
        bash run.sh "$trial"
    done
    exit 0;;
 d62|d63|d63-a|d63-b|d63-c|d63-d|d66|d67)
    export DD_SIZE=300m-31250
    ROOT="$ROOT/datadecide-$DD_SIZE"
    variant=flex
    balance=()
    if [[ "$mode" != d62 ]]; then
        variant=balanced
        case "$mode" in
            d63|d63-a) mode=d63-a; balance=(--cross-share 0.5);;
            d63-b) balance=(--cross-share 1);;
            d63-c) balance=(--cross-share 0.8);;
            d63-d) balance=(--cross-share 0.5 --project-channels);;
            d66) balance=(--cross-share 0.5 --feature-match);;
            d67) balance=(--cross-share 0.5 --feature-match --large-rollout);;
        esac
    fi
    entry=cpt.py
    source_run="$ROOT/runs/night-d60-20270101-134525"
    batch_args=(--batch 64 --micro 8 --sequences 12800)
    if [[ "$mode" == d67 ]]; then
        batch_args=(--batch 256 --micro 32 --sequences 51200 --prefix 256 --response 256)
        if [[ -n "${MFU_PEAK_TFLOPS:-}" ]]; then
            batch_args+=(--mfu-peak-tflops "$MFU_PEAK_TFLOPS")
        fi
    fi
    set -- --datadecide --late-student --link45 --d51 --link06 d57-channels \
        --d62-source "$source_run" "${balance[@]}" --d48 channels --geometry-weight 1 \
        "${batch_args[@]}" --seed 221 --lr 5e-6 \
        --calibration 4096 --eval-every 50 --rolling-every 100;;
 d65|d65-audit)
    export DD_SIZE=300m-31250 HF_HUB_OFFLINE=1
    ROOT="$ROOT/datadecide-$DD_SIZE"
    run="$ROOT/runs/night-d60-20270101-134525"
    d60="$run/channels/rolling/step_00500"
    mapfile -t d63runs < <(find "$ROOT/runs" -maxdepth 1 -type d -name 'balanced-d63-a-*' | sort)
    ((${#d63runs[@]})) || { echo 'D63-A run missing'; exit 1; }
    d63="${d63runs[-1]}/step_00200"
    for checkpoint in "$d60" "$d63"; do
        [[ -s "$checkpoint/model.safetensors" ]] || { echo "Missing checkpoint $checkpoint"; exit 1; }
    done
    out="$ROOT/runs/audit-d65-$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$out"
    echo "$out"
    for name in original d60 d63; do
        checkpoint=()
        case "$name" in
            d60) checkpoint=(--checkpoint "$d60");;
            d63) checkpoint=(--checkpoint "$d63");;
        esac
        echo "D65 snapshot $name"
        "$PY" -u audit64.py --root "$ROOT" --out "$out/$name" --run "$run" "${checkpoint[@]}" 2>&1 | tee "$out/$name.log"
    done
    "$PY" -u audit65.py "$out" 2>&1 | tee "$out/summary.log"
    exit 0;;
 d64|d64-audit)
    export DD_SIZE=300m-31250 HF_HUB_OFFLINE=1
    ROOT="$ROOT/datadecide-$DD_SIZE"
    run="$ROOT/runs/night-d60-20270101-134525"
    out="$ROOT/runs/audit-d64-$(date +%Y%m%d-%H%M%S)"
    echo "$out"
    "$PY" -u audit64.py --root "$ROOT" --out "$out" --run "$run" 2>&1 | tee "$out.log"
    exit 0;;
 d61|d61-audit)
    export DD_SIZE=300m-31250
    ROOT="$ROOT/datadecide-$DD_SIZE"
    variant=audit
    entry=audit61.py;;
 d71-resume|d71-extend)
    export DD_SIZE=300m-38750 OL_ROOT="$ROOT/datadecide-300m-38750" HF_HUB_OFFLINE=1
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}
    IFS=, read -ra dev <<< "$CUDA_VISIBLE_DEVICES"
    [[ ${#dev[@]} == 7 ]] || { echo "D71 restart requires seven GPUs"; exit 1; }
    "$PY" -c 'import sys, torch; n = torch.cuda.device_count(); print(f"D71 restart: {n} visible CUDA devices", flush=True); sys.exit(0 if n == 7 else "Check CUDA_VISIBLE_DEVICES and nvidia-smi before restarting")'
    if [[ "$mode" == d71-extend ]]; then set -- --extend "$@"; fi
    exec flock -n "$ROOT/.d51.lock" "$PY" -u resume71.py "$@";;
 d59|d60|d71)
    if [[ "$mode" == d60 ]]; then DD_SIZE=300m-31250; else DD_SIZE=300m-38750; fi
    export OL_ROOT="$ROOT/datadecide-$DD_SIZE" HF_HUB_OFFLINE=1
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
    IFS=, read -ra dev <<< "$CUDA_VISIBLE_DEVICES"
    [[ ${#dev[@]} == 8 ]] || { echo "$mode requires eight GPUs"; exit 1; }
    exec flock -n "$ROOT/.d51.lock" "$PY" -u night48.py "--$mode";;
 d51)
    export OL_ROOT="$ROOT" CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} HF_HUB_OFFLINE=1
    IFS=, read -ra dev <<< "$CUDA_VISIBLE_DEVICES"
    [[ ${#dev[@]} == 8 ]] || { echo "D51 requires eight GPUs"; exit 1; }
    exec flock -n "$ROOT/.d51.lock" "$PY" -u d51.py;;
 d50-white)
    bash run.sh d50-v03
    exec bash run.sh d50-v04;;
 d50-ablation)
    bash run.sh d50-output
    bash run.sh d50-v05
    exec bash run.sh d50-v05-balanced;;
 d50-geometry)
    bash run.sh d50-v04-var
    bash run.sh d50-v04-cov
    exec bash run.sh d50-v05;;
 d50-v03|d50-v04|d50-v04-var|d50-v04-cov|d50-output|d50-v05|d50-v05-balanced)
    ROOT="$ROOT/datadecide-300m"
    entry=cpt.py
    variant=white
    set -- --datadecide --late-student --link45 --white-geometry "${mode#d50-}" \
        --batch 64 --micro 8 --lr 2e-5 --seed 221 --sequences 12800 --calibration 288 \
        --eval-every 20 --rolling-every 50;;
 d50-a|d50-link)
    ROOT="$ROOT/datadecide-300m"
    previous=${1:-"$ROOT/runs/night-d49-20261230-142029"}
    test -s "$previous/audit/report.json" || { echo "Missing D49 audit in $previous"; exit 1; }
    entry=cpt.py
    if [[ "$mode" == d50-link ]]; then
        variant=full
        set -- --full-link-source "$previous" --sequences 12800
    else
        variant=channels
        set -- --d48 channels --d50-a "$previous" --sequences 64000
    fi
    set -- --datadecide --late-student --link45 "$@" \
        --batch 64 --micro 8 --lr 2e-5 --seed 221 --calibration 4096 \
        --eval-every 20 --rolling-every 50;;
 d48|d49)
    if [[ "$mode" == d49 ]]; then
        test -f "$ROOT/datadecide-${DD_SIZE}/pair.json" || { echo "Run d49-prepare first"; exit 1; }
        set -- --datadecide "$@"
        ROOT="$ROOT/datadecide-${DD_SIZE}"
    fi
    export OL_ROOT="$ROOT" CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} HF_HUB_OFFLINE=1
    IFS=, read -ra dev <<< "$CUDA_VISIBLE_DEVICES"
    [[ ${#dev[@]} == 8 ]] || { echo "This queue requires eight GPUs"; exit 1; }
    exec flock -n "$ROOT/.night48.lock" "$PY" -u night48.py "$@";;
 d47) entry=d47.py; variant=audit;;
 d46-baseline)
    "$PY" -u late.py "$ROOT"
    entry=eval_dolma.py; variant=heldout; set -- --late-baseline "$@";;
 d45|d46)
    if [[ "$mode" == d46 ]]; then
        "$PY" -u late.py "$ROOT"
        set -- --late-student "$@"
    fi
    common=(--link45 --lr 1e-5 --batch 64 --micro 8 --sequences 6400 --calibration 4096 --eval-every 20 --rolling-every 50 "$@")
    bash run.sh "$mode-smoke" "${common[@]}" --calibration 32
    exec bash run.sh "$mode-train" "${common[@]}";;
 d45-smoke|d45-train|d46-smoke|d46-train)
    entry=cpt.py
    variant=link
    if [[ "$mode" == d4[56]-smoke ]]; then set -- --smoke "$@"; fi;;
 d42) entry=eval_dolma.py; variant=delta; set -- --audit-delta "$@";;
 d43|d44)
    map=$(realpath -e "${D42_MAP:-$ROOT/runs/d42-latest.json}") || { echo 'Run d42 first'; exit 1; }
    common=(--delta-map "$map" --lr 5e-6 --batch 8 --micro 1 --sequences 4000 --eval-every 20 --rolling-every 50 "$@")
    bash run.sh "$mode-smoke" "${common[@]}"
    exec bash run.sh "$mode-train" "${common[@]}";;
 d43-smoke|d43-train|d44-smoke|d44-train)
    entry=cpt.py
    variant=delta
    if [[ "$mode" == d44-* ]]; then set -- "$@" --debiased --delta-alpha 10; fi
    if [[ "$mode" == d4[34]-smoke ]]; then set -- --smoke "$@"; fi;;
 dolma-eval) entry=eval_dolma.py; variant=heldout;;
 d40)
    common=(--flex-kd --lr 5e-6 --batch 8 --micro 1 --sequences 4000 --eval-every 20 --rolling-every 50 "$@")
    bash run.sh d40-smoke "${common[@]}"
    exec bash run.sh d40-train "${common[@]}";;
 d40-smoke|d40-train)
    entry=cpt.py
    variant=flexkd
    if [[ "$mode" == d40-smoke ]]; then set -- --smoke "$@"; fi;;
 diloco)
    common=(--offline-rd --lr 2e-5 --cpt-share 0.10 --local-steps 16 --eval-every 32 --rolling-every 64 "$@")
    bash run.sh diloco-smoke "${common[@]}"
    exec bash run.sh diloco-train "${common[@]}";;
 bench-diloco)
    bench=$(mktemp -d "$ROOT/runs/bench-XXXXXXXX")
    common=(--offline-rd --lr 2e-5 --cpt-share 0.10 --eval-every 32 --rolling-every 64 --bench-steps 16 "$@")
    OL_BENCH_OUT="$bench/ddp" bash run.sh bench-ddp "${common[@]}" --local-steps 0
    OL_BENCH_OUT="$bench/local" bash run.sh bench-local --local-steps 16 "${common[@]}"
    "$PY" - "$bench" <<'PYBENCH'
import json, sys
from pathlib import Path
rates = []
for name in ("ddp", "local"):
    row = json.loads((Path(sys.argv[1])/name/"metrics.jsonl").read_text().splitlines()[-1])
    rates.append(row["bench_tokens_per_second"])
    print(f'{name}: {rates[-1]:.0f} tok/s, {row["bench_seconds"]:.2f} s, outer {row["bench_outer_seconds"]:.2f} s')
print(f'DiLoCo / DDP: {rates[1]/rates[0]:.3f}x')
PYBENCH
    exit 0;;
 bench-ddp|bench-local|diloco-smoke|diloco-train)
    entry=cpt.py
    variant=offline-rd
    if [[ "$mode" == diloco-smoke ]]; then set -- --smoke "$@"; fi;;
 d39)
    common=(--offline-rd --lr 2e-5 --cpt-share 0.10 "$@")
    bash run.sh d39-smoke "${common[@]}"
    exec bash run.sh d39-train "${common[@]}";;
 d39-smoke|d39-train)
    entry=cpt.py
    variant=offline-rd
    if [[ "$mode" == d39-smoke ]]; then set -- --smoke "$@"; fi;;
 d38)
    "$PY" -c 'import zstandard' 2>/dev/null || uv pip install --python "$PY" 'zstandard==0.23.0'
    "$PY" -u dolma.py "$ROOT"
    bash run.sh d38-smoke "$@"
    exec bash run.sh d38-train "$@";;
 d38-smoke|d38-train)
    entry=cpt.py
    variant=cpt
    if [[ "$mode" == d38-smoke ]]; then set -- --smoke "$@"; fi;;
 d37)
    export D37_START=$(date +%s)
    common=(--teacher-io --normalized --batch 256 --micro 8 --eval-every 25 --rolling-every 50 "$@")
    bash run.sh smoke "${common[@]}" --steps 2
    exec bash run.sh d37-train "${common[@]}";;
 d37-train) variant=teacher-io; set -- --steps 2000 --hours 8 "$@";;
 d35)
    ckpt=${D33_CKPT:-$ROOT/runs/d33-rms-normalized-20261229-014317/step_00100}
    common=(--normalized --from-d33 "$ckpt" --batch 256 --micro 8 "$@")
    bash run.sh smoke "${common[@]}" --steps 102
    exec bash run.sh d35-train "${common[@]}";;
 d35-train) variant=d35-rms; set -- --steps 500 "$@";;
 d34|d36)
    if [[ "$mode" == d36 ]]; then
        set -- --swap-embeddings "${1:-${D33_CKPT:-$ROOT/runs/d33-rms-normalized-20261229-014317/step_00100}}"
    fi
    export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    out="$ROOT/runs/$mode-$(date +%Y%m%d-%H%M%S)"
    echo "$out/report.json"
    exec "$PY" -u d34.py --root "$ROOT" --out "$out" "$@";;
 d33) bash run.sh smoke --normalized && exec bash run.sh normalized "$@"; exit 1;;
 normalized) variant=d33-rms; set -- --normalized "$@";;
 probe) set -- --probe "${1:?Provide checkpoint directory}";;
 pilot) bash run.sh smoke && exec bash run.sh train "$@"; exit 1;;
 smoke) set -- --steps 2 --smoke "$@";;
 train) ;;
 *) echo 'Use bash olmicro/run.sh prepare|smoke|train|pilot|d33|d34|d35|d36|d37|d38|d39|d40|d42|d43|d43-audit|d44|d44-audit|d45|d46-baseline|d46|d47|d48|d49-prepare|d49|d50-a|d50-link|d50-white|d50-v03|d50-v04|d50-ablation|d50-geometry|d50-v04-var|d50-v04-cov|d50-output|d50-v05|d50-v05-balanced|d51-ablation|d51-[a-h]|d51|d52|d52-[a-e]|d53|d53-[a-e]|d54|d54-diagonal|d54-b|d54-c|d54-bc|d54-long|d55-c|d55-long|d56-a|d56-b|d56-c|d56-bc|d57-b|d57-channels|d57|d58|d59|d60|d71|d71-resume|d71-extend|d61-audit|d62|d63|d63-a|d63-b|d63-c|d63-d|d63-bcd|d66|d67|d68|d69|d70-a|d70-b|dolma-eval|diloco|bench-diloco|probe'; exit 2;;
esac
test -s "$ROOT/test.npy" || { echo 'Run prepare first'; exit 1; }
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
if [[ "$mode" == smoke ]]; then OL_ROOT="$ROOT" "$PY" train.py --check-imports; fi
IFS=, read -ra dev <<< "$CUDA_VISIBLE_DEVICES"
out="$ROOT/runs/$variant-$mode-$(date +%Y%m%d-%H%M%S)"
if [[ "$mode" == bench-* ]]; then out=${OL_BENCH_OUT:?}; fi
echo "$out"
"$PY" -m torch.distributed.run --standalone --nproc-per-node="${#dev[@]}" "$entry" --root "$ROOT" --out "$out" "$@" 2>&1 | tee "$out.log"

if [[ "$mode" == d4[3456]-train ]]; then
    exec bash run.sh dolma-eval "--${mode%-train}" "$out"
fi
