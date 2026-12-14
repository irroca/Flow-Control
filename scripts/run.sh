#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${GPUS:=0,1,2,3}"
IFS=',' read -ra devices <<< "$GPUS"
export HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache/xdg" TORCH_HOME="$PWD/cache/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_CACHE_PATH="$PWD/cache/cuda"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p logs "$CUDA_CACHE_PATH"
python data/verify.py
pids=()
stamp=$(date -u +%Y%m%dT%H%M%S)
for i in "${!devices[@]}"; do
  logfile="logs/run_${stamp}_gpu${devices[$i]}.log"
  echo "GPU ${devices[$i]} -> $logfile"
  CUDA_VISIBLE_DEVICES="${devices[$i]}" python -u -m "${RUNNER:-scripts.generate}" \
    --rank "$i" --workers "${#devices[@]}" "$@" >"$logfile" 2>&1 &
  pids+=($!)
done
code=0
for p in "${pids[@]}"; do wait "$p" || code=1; done
exit "$code"
