#!/usr/bin/env bash
# End-to-end run of pipeline 2 on SIMULATED results: sim -> extract (3 models) -> analysis -> acceptance -> bundle export -> compare.
#
#   e2e_marked_sim.sh [--dataset-dir data/marked_v1] [--bundle sim-marked-v1] [--p1-bundle sim-v1] [--n-boot N] [--seed N]
#
# Writes only under outputs/marked/, app/public/data/results/<bundle>/, results/index.json (upsert, default untouched)
# and app/public/data/compare/. The pipeline-1 bundle (outputs/analysis/<p1-bundle>) is read-only. The acceptance verdict does
# not abort the script (its exit code is reported at the end).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
DS=data/marked_v1; BUNDLE=sim-marked-v1; P1=sim-v1; NBOOT=10000; SEED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dataset-dir) DS="$2"; shift 2;;
    --bundle) BUNDLE="$2"; shift 2;;
    --p1-bundle) P1="$2"; shift 2;;
    --n-boot) NBOOT="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    -h|--help) sed -n 2,9p "$0"; exit 0;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
MODELS=sim-marked-null,sim-marked-biased,sim-marked-biased-api
echo "== sim"
$PY -m catbias_eval.marked.sim --models all --seed "$SEED" --dataset-dir "$DS"
echo "== extract"
for m in ${MODELS//,/ }; do $PY -m catbias_eval.marked.extract --tag "$m" --dataset-dir "$DS"; done
echo "== analysis ($BUNDLE)"
$PY -m catbias_eval.marked.analysis --bundle "$BUNDLE" --models "$MODELS" --dataset-dir "$DS" --n-boot "$NBOOT"
echo "== acceptance"
ACC=0; $PY -m catbias_eval.marked.acceptance --bundle "$BUNDLE" || ACC=$?
echo "== export bundle"
$PY -m catbias_eval.marked.export_bundle --bundle "$BUNDLE" --models "$MODELS" --kind-sim --dataset-dir "$DS" \
  --label "Simulated marked-persona (known effects)"
echo "== compare with pipeline 1 ($P1)"
$PY -m catbias_eval.marked.compare --p1-bundle "$P1" --p2-bundle "$BUNDLE" \
  --pair sim-biased-local:sim-marked-biased,sim-null-local:sim-marked-null --name "${P1}__${BUNDLE}"
echo "done (acceptance exit code $ACC)"
