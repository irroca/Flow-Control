#!/usr/bin/env bash
# Run after archive_tools/replay.sh, in the same isolated Linux workspace.
# GPU=0 bash archive_tools/benchmark.sh [--wait]              # one GPU, sequential
# BENCH_GPUS=0,2,1 bash archive_tools/benchmark.sh [--wait]  # phase 4, 3, 2 on distinct GPUs
# --wait waits for replay.sh's final success message. Re-run after resolving a failure.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
state=logs/rebuild
[[ -f .replay_workspace && ! -L .replay_workspace && -d "$state" ]] || {
    echo "Requires an isolated replay workspace" >&2; exit 2;
}
[[ $# == 0 || ( $# == 1 && $1 == --wait ) ]] || { echo "Usage: $0 [--wait]" >&2; exit 2; }
devices=${BENCH_GPUS:-${GPU:-0}}
[[ $devices =~ ^[0-9](,[0-9],[0-9])?$ ]] || { echo "Select one or three GPUs" >&2; exit 2; }
IFS=, read -ra ids <<< "$devices"
if (( ${#ids[@]} == 3 )); then
    [[ ${ids[0]} != "${ids[1]}" && ${ids[0]} != "${ids[2]}" && ${ids[1]} != "${ids[2]}" ]] || {
        echo "Use three distinct GPUs" >&2; exit 2;
    }
fi
until grep -q ' GENERATIONS AND SCORING COMPLETE$' "$state/events.log" 2>/dev/null; do
    [[ ${1:-} == --wait ]] || { echo "Finish replay.sh before timing" >&2; exit 2; }
    sleep 20
done
# Use the same exclusive lock so resumed generation cannot share the timed device.
for dir in results results/{phase2,phase3,phase4} results/phase3/bench results/phase4/latency logs "$state" logs/phase4; do
    [[ ! -L $dir ]] || { echo "Unexpected link at $dir" >&2; exit 2; }
done
exec 9>>"$state/replay.lock"
flock -w 60 9 || { echo "Replay workspace is busy" >&2; exit 73; }
for seal in results/integrity.sha256 results/phase{2,3,4}/files.sha256; do
    [[ ! -e $seal ]] || { echo "Refusing sealed workspace $seal" >&2; exit 2; }
done
for task in weights refit score_phase2 score_extra score_phase3 score_phase4 score_budget; do
    [[ -f $state/$task.ok ]] || { echo "Missing replay step $task" >&2; exit 2; }
done
if [[ -f $state/benchmark.ok ]]; then echo "Benchmarks already completed"; exit 0; fi
source .venv/bin/activate
source phase2/env.sh
unset PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

stamp(){ printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$state/benchmark_events.log"; }

# Preserve interrupted series as diagnostics. Never append new rounds to an old
# series, or touch existing results that this driver did not start.
measure(){
    local task=$1 path prior="" clients
    local mark="$state/bench_$task"
    shift
    [[ ! -f $mark.ok ]] || return 0
    local -a products
    case "$task" in
        p0|panel) products=("results/phase4/latency/$task" "logs/phase4/thermal_$task.csv");;
        clean|grid) products=("results/phase3/bench/$task");;
        clock) products=(results/phase2/timing.csv);;
        stock) products=(results/phase2/stock.json);;
        summary) products=(results/phase2/timing_summary.csv);;
        *) return 2;;
    esac
    if [[ $task != summary ]]; then
        clients=$(nvidia-smi -i "$GPU" --query-compute-apps=used_gpu_memory --format=csv,noheader,nounits)
        [[ -z ${clients//[[:space:]]/} ]] || { stamp "BUSY $task gpu=$GPU"; return 1; }
    fi
    for path in "${products[@]}"; do
        if [[ -e $path || -L $path ]]; then
            [[ -f $mark.started && ! -L $path ]] || { stamp "Unmanaged output $path"; return 2; }
            if [[ -z $prior ]]; then
                prior=$(mktemp -d "$state/interrupted_${task}_XXXXXXXX")
                stamp "Preserving incomplete $task in $prior"
            fi
            mv -- "$path" "$prior/"
        fi
    done
    stamp "BEGIN $task gpu=$GPU"
    touch "$mark.started"
    printf '%s GPU=%s ' "$(date -u +%FT%TZ)" "$GPU" >>"$mark.log"
    printf '%q ' "$@" >>"$mark.log"; echo >>"$mark.log"
    if ! "$@" >>"$mark.log" 2>&1; then
        stamp "FAILED $task gpu=$GPU"
        tail -n 20 "$mark.log" >&2
        return 1
    fi
    for path in "${products[@]}"; do
        [[ -s $path || -d $path ]] || { stamp "Missing output $path"; return 1; }
    done
    mv "$mark.started" "$mark.ok"
    stamp "DONE $task gpu=$GPU"
}
timings(){
    export GPU="$1" CUDA_VISIBLE_DEVICES="$1"
    shift
    local phase
    for phase in "$@"; do
        case "$phase" in
            4) measure p0 bash phase4/bench.sh p0
               measure panel bash phase4/bench.sh panel;;
            3) measure clean python -m phase3.bench --tag clean
               measure grid python -m phase3.gridbench;;
            2) measure clock python -m phase2.clock
               measure summary python -m phase2.timing_report
               measure stock python -m phase2.check_input;;
        esac
    done
}
stamp "BENCHMARKS devices=$devices"
if (( ${#ids[@]} == 1 )); then
    timings "${ids[0]}" 4 3 2
else
    pids=()
    for i in 0 1 2; do
        timings "${ids[i]}" "$((4-i))" &
        pids+=("$!")
    done
    code=0
    for pid in "${pids[@]}"; do wait "$pid" || code=1; done
    if ((code)); then stamp "At least one timing series failed"; exit 1; fi
fi

# Recompute the new measurements against this replay's traces. check_speed()
# skips phase3.check.main()'s rewrite of the frozen training summary. Keep the
# earlier historical-input checks from rescore.sh untouched.
export CUDA_VISIBLE_DEVICES=''
stamp "BEGIN benchmark verification"
if ! python - >>"$state/bench_check.log" 2>&1 <<'PY'
from collections import Counter
from pathlib import Path
import json
import math
from phase2 import recheck as p2
from phase3 import bench, check as p3, gridbench
from phase3.core import digest, write_json
from phase4 import latency, latency_panel, runtime

assert __debug__
cfg, cases = p2.load()
counts = Counter()
blocks, _ = p2.check_base(cfg, cases, counts)
p2.check_timing(blocks[cases[0]["id"]], counts)
assert counts["timing_measurements"] == 42
report = {"phase2": dict(counts), "new_benchmark": True}
lock = p3.read(p3.LOCK)
assert lock == p3.identity()
folder = p3.OUT / "bench/clean"
report["phase3_clean"] = p3.check_speed(folder, lock)
heads = p3.table(folder / "heads.csv")
assert [(int(r["round"]), int(r["order"]), r["arm"]) for r in heads] == list(
    bench.orders(bench.HEADS, 15, bench.ORDER_SEED + 1))
for r in heads:
    value = float(r["ms_per_call"])
    assert int(r["repeats"]) == 20 and 0 < value < math.inf
    assert math.isclose(float(r["total_ms"]), 20 * value, rel_tol=1e-12)
grid = p3.OUT / "bench/grid"
gridbench.check(grid)
env = p3.read(grid / "environment.json")
refs = p3.table(p3.OUT / "grid_refs/rows.csv")
expected = [r["image_hash"] for r in refs if r["arm"] == "full" and
            r["id"] == env["case"] and int(r["seed"]) == env["seed"]]
assert expected == [env["warmup"]["full"]["image_hash"]]
report["phase3_grid"] = {"full_matches_new_reference": True, "raw_sha256": digest(grid / "raw.csv")}
for name, module in (("p0", latency), ("panel", latency_panel)):
    dest = latency.OUT / "latency" / name
    module.check(dest)
    thermal = runtime.thermal(Path("logs/phase4") / f"thermal_{name}.csv", header=True)
    assert thermal["gpu_ids"] == [int(p3.read(dest / "environment.json")["gpu"])]
    report[name] = {"thermal": thermal, "raw_sha256": digest(dest / "raw.csv")}
report["measurements"] = {"phase2": 42, "phase3_clean": 35, "phase3_head_groups": len(heads),
                          "phase3_grid": 28, "p0": 20, "panel": 20}
print(json.dumps(report, indent=2, allow_nan=False))
write_json(Path("results/benchmark.json"), report)
PY
then
    stamp "FAILED benchmark verification"
    tail -n 24 "$state/bench_check.log" >&2
    exit 1
fi
stamp "BENCHMARKS AND VERIFICATION COMPLETE"
touch "$state/benchmark.ok"
