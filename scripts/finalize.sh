#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:-pilot}"
case "$name" in pilot|budget) ;; *) exit 2 ;; esac
export HF_HOME="$PWD/cache/hf" XDG_CACHE_HOME="$PWD/cache/xdg" CUDA_CACHE_PATH="$PWD/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python -u -m scripts.score --config "configs/$name.json" --run "runs/$name" --out "results/$name"
python -m scripts.gallery --run "runs/$name" --out "results/$name"
