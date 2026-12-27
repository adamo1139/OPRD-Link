#!/bin/bash
# Train D25 from Run15 only.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec bash run_geometry.sh var1000
