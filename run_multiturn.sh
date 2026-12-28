#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${LINK_ROOT:-/media/nvme_2tb/maked/poziomka_link}
ASSETS=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
LIMIT=${SFT_LIMIT:-4096}
[[ "$LIMIT" =~ ^[1-9][0-9]*$ ]] || exit 2
export SFT_DATA="$ROOT/data/v8-jakosc50-off-multi-$LIMIT-20k"
export SFT_MODEL="${SFT_MODEL:-$ASSETS/models/poziomka_instruct_eksperyment_bieg15_5214.}"
export SFT_TAG="${SFT_TAG:-$(basename "$SFT_MODEL" .)-multi-$LIMIT}"
case "${1:-}" in
  prepare) exec bash "$HERE/run_sft_pp8.sh" prepare --min-turns 2 --limit "$LIMIT" ;;
  smoke|train) exec bash "$HERE/run_sft_pp8.sh" "$1" --micro-tokens "$LIMIT" --rolling-every 0 ;;
  *) echo "Use prepare, smoke or train"; exit 2 ;;
esac
