#!/bin/bash
# Keep the five processes in this terminal. Ctrl+C stops only this group of servers.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}/eval-v05
py=${SGLANG_PY:-$HOME/projects/sglang/bin/python}
modes=(spectrum corr cov bw var)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_ENABLE_JIT_DEEPGEMM=0
"$py" - "$root" "${modes[@]}" <<'PY'
import json, socket, sys
from pathlib import Path
for gpu, mode in enumerate(sys.argv[2:]):
    path = Path(sys.argv[1]) / mode
    marker = path / ".ready"
    if not marker.is_file() or (path/"model.safetensors").stat().st_size != json.loads(marker.read_text())["size"]:
        sys.exit(f"Missing verified model {mode}. Run download_v05.py first.")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("0.0.0.0",2300+gpu))
PY
pids=()
stop_servers() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  wait || true
}
trap stop_servers EXIT
trap 'exit 130' INT TERM
for gpu in "${!modes[@]}"; do
  mode=${modes[gpu]}
  port=$((2300+gpu))
  name=poziomka-link-v05-$mode-200
  log="$root/$mode.log"
  echo "GPU $gpu  $port  $name  $log"
  CUDA_VISIBLE_DEVICES="$gpu" setsid bash ./with_cuda_libs.sh "$py" -m sglang.launch_server \
    --model-path "$root/$mode" --served-model-name "$name" --trust-remote-code \
    --host 0.0.0.0 --port "$port" --context-length 16384 --mem-fraction-static 0.85 \
    --dtype bfloat16 --max-running-requests 80 --cuda-graph-max-bs 80 \
    --chunked-prefill-size 2048 >"$log" 2>&1 &
  pids+=("$!")
  deadline=$((SECONDS+1200))
  until curl --max-time 4 -fs "http://127.0.0.1:$port/v1/models" | grep -qF "$name"; do
    for i in "${!pids[@]}"; do
      kill -0 "${pids[i]}" 2>/dev/null || { tail -40 "$root/${modes[i]}.log"; exit 1; }
    done
    (( SECONDS < deadline )) || { tail -40 "$log"; exit 1; }
    sleep 3
  done
  echo "Ready $name"
done
echo "All five servers ready. Ctrl+C stops them."
wait -n || true
echo "One server exited. See $root/*.log" >&2
exit 1
