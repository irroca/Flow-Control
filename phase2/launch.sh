#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
IFS=, read -ra gpus <<< "${GPUS:-0,1,2,3}"
pids=()
for rank in "${!gpus[@]}"; do
  id=${gpus[$rank]}
  if [[ $(nvidia-smi -i "$id" --query-gpu=memory.free --format=csv,noheader,nounits) -lt 20500 ]]; then
    echo "Insufficient free VRAM on $id"
    exit 1
  fi
done
stamp=$(date -u +%Y%m%dT%H%M%S)
for rank in "${!gpus[@]}"; do
  id=${gpus[$rank]}
  log="logs/p2_${stamp}_gpu$id.log"
  echo "GPU $id -> $log"
  CUDA_VISIBLE_DEVICES="$id" python -u -m phase2.run --rank "$rank" --workers "${#gpus[@]}" "$@" >"$log" 2>&1 &
  pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit "$code"
