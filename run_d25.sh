#!/bin/bash
# Publish and verify all three D24 models before cleanup and the fresh Run15 run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
assets=${LINK_ASSETS:-/media/nvme_2tb/maked/poziomka_oprd_bridge}
root=/media/nvme_2tb/maked/poziomka_link
[[ "${LINK_ROOT:-$root}" == "$root" ]] || { echo "D24 archive requires $root"; exit 1; }
export HF_XET_CACHE="$root/hf-cache/xet"
"${LINK_PY:-$assets/.venv-train/bin/python}" -u archive_d24.py --publish --cleanup
exec bash run_geometry.sh var1000
