#!/usr/bin/env bash
# Run in a NEW persistent working copy with the original train/ and reference grid traces.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
test -f .replay_workspace && test ! -e results/phase4/files.sha256 && test ! -e results/integrity.sha256 || { echo "Use an isolated unsealed replay directory"; exit 2; }
mkdir -p logs/rebuild results/phase4 results/phase3 runs cache
exec 9>logs/rebuild/replay.lock
flock -n 9 || exit 73
source .venv/bin/activate
source phase2/env.sh
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE
export GPUS="${GPUS:-0,1,2,3}"
first="${GPUS%%,*}"
root="$PWD"
stamp(){ printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a logs/rebuild/events.log; }
run(){
    local task="$1"; shift
    if [[ -e logs/rebuild/$task.ok ]]; then return 0; fi
    stamp "BEGIN $task"
    printf '%q ' "$@" >>logs/rebuild/$task.log; echo >>logs/rebuild/$task.log
    "$@" >>logs/rebuild/$task.log 2>&1 || { local rc=$?; stamp "FAILED $task $rc"; tail -n 20 logs/rebuild/$task.log; return "$rc"; }
    touch logs/rebuild/$task.ok
    stamp "DONE $task"
}
score(){
    local label=$1;shift
    run "score_$label" bash archive_tools/rescore.sh "$label" "$@"
}
encode(){
 CUDA_VISIBLE_DEVICES="$first" python -m phase2.encode || return
 CUDA_VISIBLE_DEVICES="$first" python -m phase3.data || return
 CUDA_VISIBLE_DEVICES="$first" python - <<'PY' || return
from phase2.intervene import encode
from phase3.gridtest import jobs
encode([(c,s,c['prompt']) for c,s in list(jobs("test",2))[::2]])
PY
 CUDA_VISIBLE_DEVICES="$first" python -m phase4.design
}
checkinputs(){
 python data/verify.py || return
 python - <<'PY'
import json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from phase4.prepare import inspect,load
from phase4.run import signature
from phase3.references import identity
from phase2.prepare import candidates
from phase3.learner import load_head
data=sum([load(p) for p in ('data/cases.json','data/phase2/cases.json','data/phase3/cases.json','data/phase3_grid/cases.json','data/phase4/cases.json')],[])
assert len(candidates())==719
with ThreadPoolExecutor(6) as t: assert list(t.map(inspect,data))==load('data/phase4/audit.json')['images']
assert len(data)==652
assert signature()==load('configs/phase4.lock.json')
assert identity()==load('configs/phase3_test.lock.json')
for k in ('linear','point','cache','conv'): print(k,sum(p.numel() for p in load_head(k).parameters()))
print('Verified source images, both crops, inference and study locks, and original checkpoints')
PY
}
refit(){
 local dest="$root/retrain"
 mkdir -p "$dest" || return
 for name in configs data cache phase2 phase3 scripts; do
   if [[ ! -e "$dest/$name" ]]; then ln -s "../$name" "$dest/$name" || return;fi
 done
 ( cd "$dest" && PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$first" WORKERS=1 RANK=0 python -m phase3.train ) || return
 python - <<'PY'
from pathlib import Path
import json,torch,hashlib
from safetensors.torch import load_file
summary={}
for arm in ['linear','point','conv','cache']:
 p=Path('results/phase3/train')/(arm+'.safetensors')
 q=Path('retrain')/p
 a,b=[json.loads(f.with_suffix('.json').read_bytes()) for f in (p,q)]
 x,y=load_file(str(p)),load_file(str(q))
 assert set(x)==set(y)
 delta=max((x[k]-y[k]).abs().max().item() for k in x)
 summary[arm]=dict(source_match=a['sources']==b['sources'],config_match=a['config']==b['config'],best_steps=[a['best_step'],b['best_step']],loss_curve_match=a['history']==b['history'],weights_sha256=[a['weights_sha256'],b['weights_sha256']],max_abs_tensor_diff=delta)
 assert b['weights_sha256']==hashlib.sha256(q.read_bytes()).hexdigest()
print(summary)
Path('retrain/comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
PY
}
switch_grid(){
    if [[ ! -e original/preflight_grid_trace && -d results/phase3/grid/trace ]]; then
        mv results/phase3/grid/trace original/preflight_grid_trace || return
    fi
    test -d original/preflight_grid_trace
}
gpu_ready(){
    local id
    for id in ${GPUS//,/ }; do
        local mb
        mb=$(nvidia-smi -i "$id" --query-gpu=memory.free --format=csv,noheader,nounits) || return
        [[ $mb -ge 32000 ]] || { echo "Insufficient memory on card $id"; return 1; }
    done
}
# The phase 4 signature reads the newly verified inventory. A fresh workspace
# only contains the reference inventory under original/.
run weights python -m phase4.verify_models
cmp results/phase4/models.json original/results/phase4/models.json
run inputs checkinputs
run unittest python -B -m unittest discover -s tests
gpu_ready
run text encode
# Rebuild the primary evidence first. Each GPU warms up against the locked earlier run.
if [[ ! -e logs/rebuild/score_phase4.ok ]]; then score phase4 --watch & p4=$!; fi
run generate4 bash phase4/launch.sh
run train_features bash phase3/launch.sh collect --mode cache
run refit refit
run move_old_trace switch_grid
run grid bash phase3/launch.sh gridtest generate
score grid & sg=$!
run val bash phase3/launch.sh infer --plan configs/phase3_val.json
run test bash phase3/launch.sh infer --plan configs/phase3_test.json
wait "$sg"
run refs_grid bash phase3/launch.sh gridrefs generate
run refs_test bash phase3/launch.sh references
if [[ ! -e logs/rebuild/score_phase2.ok ]]; then score phase2 --watch & p2=$!; fi
run generate2 bash phase2/launch.sh
run tail bash phase2/tail_run.sh
run colors bash phase2/color_run.sh
run factorial bash phase2/factorial_run.sh
run oracle bash phase3/launch.sh collect --mode oracle
run probe bash phase3/launch.sh probe
run positions bash phase3/launch.sh positions
run relocate bash phase3/launch.sh relocate
score phase3 & s3=$!
if [[ -n "${p2:-}" ]]; then wait "$p2"; fi
score extra & ext=$!
run pilot bash scripts/run.sh
score pilot --cuda
run budget env RUNNER=scripts.budget bash scripts/run.sh --config configs/budget.json --run runs/budget
score budget --cuda
if [[ -n "${p4:-}" ]]; then wait "$p4"; fi
wait "$s3"
wait "$ext"
stamp "GENERATIONS AND SCORING COMPLETE"
