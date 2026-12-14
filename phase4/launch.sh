#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
mkdir -p logs/phase4 results/phase4 runs/phase4
IFS=, read -ra devices <<< "${GPUS:-0,1,2,3}"
stamp=$(date -u +%Y%m%dT%H%M%S)
for device in "${devices[@]}"; do
  free=$(nvidia-smi -i "$device" --query-gpu=memory.free --format=csv,noheader,nounits)
  (( free>=21500 )) || { echo "Insufficient free GPU memory on $device"; exit 2; }
done
pids=()
for rank in "${!devices[@]}"; do
  device=${devices[$rank]}
  logfile="logs/phase4/generate_${stamp}_gpu$device.log"
  echo "worker $rank -> $logfile"
  CUDA_VISIBLE_DEVICES=$device WORKERS=${#devices[@]} RANK=$rank python -u -m phase4.run generate >"$logfile" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "Generation exit $status"
exit "$status"
