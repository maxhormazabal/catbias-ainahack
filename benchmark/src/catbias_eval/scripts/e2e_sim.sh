#!/usr/bin/env bash
# End-to-end run on SIMULATED results: generate 5 sim models -> extract -> analysis -> export dataset/system/bundle
# [-> app check + build under the shared lock]. Per-seed work dirs: outputs/sim/seeds/<seed>/{raw,extracted,analysis}.
#
#   e2e_sim.sh [--dataset-dir DIR] [--seed N] [--embed hash|real] [--bundle sim-v1] [--default] [--build] [--n-boot N]
#
# Defaults: dataset outputs/standin/v2 (or $CATBIAS_DATASET_DIR), seed 0, embed hash, bundle sim-v1, n_boot 10000.
# Real embedders run on CPU unless CATBIAS_EMBED_DEVICE is set (GPUs 0,1,3,4 are reserved for model runs).
# Calibration / acceptance (not part of this script):
#   sim_runner.py truth; sim_runner.py seeds --seeds 0-19 --jobs 16; sim_runner.py calibrate --seeds 0-19
#   sim_runner.py seeds --seeds 100-104 --jobs 5; sim_runner.py real --seeds 100-104
#   pytest tests/eval/test_acceptance_sim.py -m "slow or embeddings"   (writes outputs/sim/acceptance.json)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
RUN="$PY $ROOT/src/catbias_eval/scripts/sim_runner.py"
SEED=0; EMBED=hash; BUNDLE=sim-v1; BUILD=0; DEFAULT=""; NBOOT=10000; LABEL=""
DS="${CATBIAS_DATASET_DIR:-outputs/standin/v2}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dataset-dir) DS="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --embed) EMBED="$2"; shift 2;;
    --bundle) BUNDLE="$2"; shift 2;;
    --n-boot) NBOOT="$2"; shift 2;;
    --label) LABEL="$2"; shift 2;;
    --default) DEFAULT="--default"; shift;;
    --build) BUILD=1; shift;;
    -h|--help) sed -n 2,13p "$0"; exit 0;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
export CATBIAS_DATASET_DIR="$DS"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
[ -f "$ROOT/outputs/sim/ground_truth.json" ] || $RUN truth
echo "== generate + extract + analysis (seed $SEED, embed $EMBED, dataset $DS)"
$RUN seeds --seeds "$SEED" --jobs 1 --embed hash --n-boot "$NBOOT"
echo "== export dataset / system"
$PY -m catbias_eval.export.export_dataset --dataset-dir "$DS"
$PY -m catbias_eval.export.export_system --dataset-dir "$DS"
echo "== export bundle $BUNDLE"
LBL=(); [ -n "$LABEL" ] && LBL=(--label "$LABEL")
$RUN export --seed "$SEED" --bundle "$BUNDLE" --embed "$EMBED" --n-boot "$NBOOT" $DEFAULT "${LBL[@]}"
if [ "$BUILD" = 1 ]; then
  echo "== app check + build (shared lock)"
  source ~/.nvm/nvm.sh
  (cd app && nvm use >/dev/null && flock "$ROOT/docs/lead_a/.app_build.lock" sh -c 'npm run check && npm run build')
  printf '{"ok": true, "bundle": "%s", "built_at": "%s"}\n' "$BUNDLE" "$(date -u +%FT%TZ)" > "$ROOT/outputs/sim/build_ok.json"
fi
echo "done"
