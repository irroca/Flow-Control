#!/usr/bin/env bash
# Complete the CPU-side reports after producer validation.
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
bash phase2/finalize.sh
python -m phase2.coarse
python -m phase2.detail
python -m phase2.timing_report
