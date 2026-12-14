#!/usr/bin/env bash
# CPU-only evidence, computed afresh in the isolated replay.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
test -f .replay_workspace && test ! -f results/integrity.sha256 && test ! -e results/phase4/files.sha256 || exit 2
exec 8>logs/rebuild/supplements.lock
flock -n 8 || exit 73
source .venv/bin/activate
source phase2/env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE
ready(){ local stage; for stage in "$@"; do until test -f "logs/rebuild/$stage.ok"; do sleep 20; done; done; }
run(){
 local item="$1"; shift
 if [[ -f logs/rebuild/supp_$item.ok ]]; then return 0; fi
 echo "$(date -u +%FT%TZ) $item"
 "$@"
 touch "logs/rebuild/supp_$item.ok"
}
run gaussian bash -c 'python -m scripts.gaussian > results/gaussian.csv'
ready score_phase4
run blind4 python -m phase4.blind build
run verify4 python -m phase4.blind verify --pixels
ready refs_test
run blind3 python -m phase3.blind build --plan configs/phase3_all.json
run blindgrid python -m phase3.gridblind build
run verifygrid python -m phase3.gridblind verify
ready score_phase2
run dev python -m phase2.analyze --dev
run coarse python -m phase2.coarse --dev
run detail python -m phase2.detail --dev
ready probe
# Compute the full statistics even on hosts without CJK fonts. Render locally.
run probe python -c 'from phase3 import probe_report as p; p.plot=lambda *args:None; p.main()'
ready score_budget
run overview python -m scripts.overview
echo "$(date -u +%FT%TZ) supplementary checks complete"
touch logs/rebuild/supplements.ok
