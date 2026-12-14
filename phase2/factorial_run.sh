#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
IFS=, read -ra gpus <<< "${GPUS:-0,1,2,3}"
pids=()
stamp=$(date -u +%Y%m%dT%H%M%S)
for id in "${gpus[@]}"; do
  if [[ $(nvidia-smi -i "$id" --query-gpu=memory.free --format=csv,noheader,nounits) -lt 20500 ]]; then
    echo "Insufficient free VRAM on $id"
    exit 1
  fi
done
for rank in "${!gpus[@]}"; do
  id=${gpus[$rank]}
  log="logs/factorial_${stamp}_gpu$id.log"
  echo "GPU $id -> $log"
  CUDA_VISIBLE_DEVICES="$id" python -u -m phase2.factorial --rank "$rank" --workers "${#gpus[@]}" >"$log" 2>&1 &
  pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit "$code"
