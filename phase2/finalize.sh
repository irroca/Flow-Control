#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
python -m phase2.seal
python -m phase2.analyze
python -m phase2.gallery
