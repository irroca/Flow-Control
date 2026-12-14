#!/usr/bin/env bash
# Dedicated post-study timing with an independent record of thermal status.
set -euo pipefail
cd "$(dirname "$0")/.."
source phase2/env.sh
gpu="${GPU:-0}"
run="${1:-p0}"
suffix="${2:-}"
if [[ "$run" == panel ]]; then module=phase4.latency_panel
elif [[ "$run" == p0 ]]; then module=phase4.latency
else echo "Use p0 or panel" >&2; exit 2
fi
[[ "$gpu" =~ ^[0-9]+$ && "$suffix" =~ ^[a-zA-Z0-9_-]*$ ]] || exit 2
tag="$run$suffix"
monitor="logs/phase4/thermal_$tag.csv"
mkdir -p logs/phase4
[[ ! -e "$monitor" && ! -e "results/phase4/latency/$tag" ]] || { echo "Existing timing tag" >&2; exit 2; }
nvidia-smi -i "$gpu" --query-gpu=timestamp,index,temperature.gpu,clocks.current.sm,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,power.draw --format=csv,nounits -l 4 >"$monitor" &
monitor_pid=$!
finish_sampling() {
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
}
trap finish_sampling EXIT
CUDA_VISIBLE_DEVICES="$gpu" python -u -m "$module" --tag "$tag"

