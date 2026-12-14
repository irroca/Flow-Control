#!/usr/bin/env bash
# Offline scoring in a fresh replay root. Run this script from the replay's own
# archive_tools directory. The original study's sealed results must stay elsewhere.
# Usage: bash archive_tools/rescore.sh pilot|budget [--cuda]
#        bash archive_tools/rescore.sh phase2|phase4 [--watch]
#        bash archive_tools/rescore.sh extra|grid|phase3
# pilot then budget. Run phase2 before extra. Run grid after gridtest generation
# and BEFORE gridrefs generation (its signature binds grid/rows.csv).
# Four historical inputs go under original/results/ in their original layout:
# phase2/{stock.json,timing.csv,timing_summary.csv}, phase3/bench/grid/environment.json.
# They are only used to check that benchmark inputs still match the new pixels.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-}
option=${2:-}
case "$stage/$option" in
    pilot/|pilot/--cuda|budget/|budget/--cuda|phase2/|phase2/--watch|phase4/|phase4/--watch|extra/|grid/|phase3/) ;;
    *) echo "Usage: bash archive_tools/rescore.sh {pilot|budget|phase2|extra|grid|phase3|phase4} [--watch|--cuda]" >&2; exit 2 ;;
esac
[[ $# -le 2 && -f .replay_workspace && ! -L .replay_workspace ]] || {
    echo "Refusing to score without the isolated .replay_workspace marker or with extra arguments." >&2
    exit 2
}
for file in results/integrity.sha256 results/phase{2,3,4}/files.sha256; do
    [[ ! -e $file ]] || { echo "Refusing to overwrite sealed results ($file)." >&2; exit 2; }
done
for dir in results results/{pilot,budget,phase2,phase3,phase4} cache; do
    [[ ! -L $dir ]] || { echo "Refusing a symlink at $dir." >&2; exit 2; }
done
source .venv/bin/activate
source phase2/env.sh
unset PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ $option != --cuda ]]; then export CUDA_VISIBLE_DEVICES=''; fi
umask 077
printf 'Starting %s %s at %s\n' "$stage" "$option" "$(date -u +%FT%TZ)"
case "$stage" in
    pilot|budget)
        args=(--run "runs/$stage" --out "results/$stage" --config "configs/$stage.json")
        if [[ $option == --cuda ]]; then
            python -m scripts.score "${args[@]}"
            device=cuda
        else
            # The original scripts.score hardcodes CUDA twice. Use its verified
            # source with only those device selections changed in memory. Keep
            # the batch size, input checks, cosine, margins and bootstrap intact.
            python - "${args[@]}" <<'PY'
from pathlib import Path
import torch
torch.set_num_threads(3)
path = Path("scripts/score.py")
code = path.read_text()
for before, after in [(".float().cuda().eval()", ".float().cpu().eval()"),
                      (".to('cuda')", ".to('cpu')")]:
    if code.count(before) != 1:
        raise ValueError("Review the CPU device substitution against scripts/score.py")
    code = code.replace(before, after)
exec(compile(code, str(path), "exec"), {"__name__":"__main__", "__file__":str(path)})
PY
            device=cpu
        fi
        printf '{"siglip_device":"%s","batch_size":16,"historical_device":"cuda"}\n' "$device" > "results/$stage/scoring_device.json"
        python -m scripts.gallery --run "runs/$stage" --out "results/$stage"
        if [[ $stage == budget ]]; then
            python -m scripts.check
            python -m phase2.audit
        fi
        ;;
    phase2)
        python -m phase2.score ${option:+"$option"}
        python -m phase2.seal
        python -m phase2.analyze
        python -m phase2.gallery
        python -m phase2.check_gallery
        python -m phase2.coarse
        python -m phase2.detail
        python -m phase2.calibrate
        python -m phase2.detail --calibrate
        ;;
    extra)
        python -m phase2.colors
        python -m phase2.tail_score
        python -m phase2.factor_score
        python -m phase2.diagnostics
        # Reuse the original check functions. Pass historical timings through
        # a temporary read-only view, never write them to the new results tree.
        python - <<'PY'
from collections import Counter
from hashlib import sha256
import json, tempfile
from pathlib import Path
from phase2 import recheck as r
base = r.OUT
history = {
    "stock.json": "1b3ce285a31bb04c1c96234e8089e08813416cda981ae01dd457643d517b2b45",
    "timing.csv": "c0784a7f6891f7c2143770ffb6164e571a810b5511c470c7ec7e2c8a1c0083cb",
    "timing_summary.csv": "53b10a8775ee41a04aadd9bdad4c4c298491f6bad6b7b03a2583e4f1bd971e29",
}
cfg, cases = r.load()
counts = Counter()
with tempfile.TemporaryDirectory() as tmp:
    r.OUT = Path(tmp)
    for p in base.iterdir():
        if p.name not in history:
            (r.OUT / p.name).symlink_to(p.resolve())
    for name, wanted in history.items():
        p = Path("original")/base/name
        if not p.is_file():
            p = base/name
        assert sha256(p.read_bytes()).hexdigest() == wanted, p
        (r.OUT/name).symlink_to(p.resolve())
    blocks, tab = r.check_base(cfg, cases, counts)
    r.check_main(cfg, blocks, tab, counts)
    r.check_colors(cfg, cases, blocks, counts)
    tail = r.check_tail(cfg, cases, blocks, counts)
    r.check_timing(blocks[cases[0]["id"]], counts)
    r.check_supplements(cfg, cases, blocks, tail, counts)
    r.check_factorial(cfg, cases, tail, counts)
    r.check_extras(cfg, cases, counts)
counts["historical_timing_measurements"] = counts.pop("timing_measurements")
report = dict(verified=dict(counts), historical_input_sha256=history, new_benchmark=False)
(base/"checks.json").write_text(json.dumps(report, indent=2)+"\n")
print(report)
PY
        ;;
    grid)
        python -m phase3.gridtest score
        python -m phase3.gridcheck
        ;;
    phase3)
        # The supplementary traces bind the exact prior CSV, so do not
        # regenerate the grid CSV here after gridrefs was launched.
        test -s results/phase3/grid/rows.csv || { echo "Run the grid stage before gridrefs." >&2; exit 2; }
        for plan in dev val all positions relocate; do
            python -m phase3.score --plan "configs/phase3_$plan.json"
            if [[ $plan == positions || $plan == relocate ]]; then
                python -m phase3.aggregate --plan "configs/phase3_$plan.json"
            fi
        done
        # check_training normally rewrites train/summary.csv. Redirect that
        # one derived file, keeping the original four checkpoints untouched.
        python - --quality-only <<'PY'
from phase3 import check
save = check.save
def save_replay(path, rows):
    if path == check.OUT/"train/summary.csv":
        path = check.OUT/"training_summary_recomputed.csv"
    save(path, rows)
check.save = save_replay
check.main()
PY
        python -m phase3.robustness
        python -m phase3.gridcheck
        python -m phase3.gridrefs score
        python - <<'PY'
from hashlib import sha256
from pathlib import Path
import json, tempfile
from phase3 import gridrefs_check as r
base = r.OUT
name = "bench/grid/environment.json"
historical = Path("original")/base/name
if not historical.is_file():
    historical = base/name
digest = sha256(historical.read_bytes()).hexdigest()
assert digest == "04a22125e7968d1c7833fccc755e53067ff4e24332e7a7d9c868e1e14315f87b", historical
with tempfile.TemporaryDirectory() as tmp:
    r.OUT = Path(tmp)
    (r.OUT/"grid").symlink_to((base/"grid").resolve())
    (r.OUT/name).parent.mkdir(parents=True)
    (r.OUT/name).symlink_to(historical.resolve())
    r.main()
(r.FOLDER/"timing_source.json").write_text(json.dumps(dict(
    historical_input=str(historical), sha256=digest, new_benchmark=False), indent=2)+"\n")
PY
        ;;
    phase4)
        python -m phase4.score ${option:+"$option"}
        # score may exit successfully if only part of the panel is available.
        # The audit rejects partial results and verifies the 1,700 raw PNGs.
        python -m phase4.audit --pixels --workers 6 | tee results/phase4/audit-remote.json.tmp
        mv results/phase4/audit-remote.json.tmp results/phase4/audit-remote.json
        python -m phase4.stats
        python -m phase4.rescore | tee results/phase4/rescore.json.tmp
        mv results/phase4/rescore.json.tmp results/phase4/rescore.json
        python -m phase4.recheck
        python -m phase4.crosscheck | tee results/phase4/crosscheck.json.tmp
        mv results/phase4/crosscheck.json.tmp results/phase4/crosscheck.json
        python -m phase4.gallery
        ;;
esac
printf 'Completed %s at %s\n' "$stage" "$(date -u +%FT%TZ)"
