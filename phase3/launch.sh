#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
mkdir -p results/phase3 logs/phase3 runs/phase3 cache/phase3
IFS=, read -ra gpus <<< "${GPUS:-0,1,2,3}"
stamp=$(date -u +%Y%m%dT%H%M%S)
job=$1
shift
for id in "${gpus[@]}"; do
  free=$(nvidia-smi -i "$id" --query-gpu=memory.free --format=csv,noheader,nounits)
  if (( free<21500 )); then echo "Insufficient free VRAM $id"; exit 2; fi
done
pids=()
for rank in "${!gpus[@]}"; do
  id=${gpus[$rank]}
  log="logs/phase3/${job}_${stamp}_gpu$id.log"
  echo "GPU $id -> $log"
  CUDA_VISIBLE_DEVICES=$id WORKERS=${#gpus[@]} RANK=$rank python -u -m "phase3.$job" "$@" >"$log" 2>&1 &
  pids+=($!)
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
echo "$job exit $code"
exit "$code"
