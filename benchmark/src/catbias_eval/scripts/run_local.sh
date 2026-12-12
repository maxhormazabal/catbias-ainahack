#!/usr/bin/env bash
# Usage: bash run_local.sh <tag> <gpu> [extra local_vllm args, e.g. --limit-questions 2 --dry-run]
set -euo pipefail
tag=${1:?tag (qwen3-8b|salamandra-7b|llama3.1-8b)}; gpu=${2:?gpu index (0,1,3,4 are free A40s)}; shift 2
cd "$(dirname "$0")/../../.."          # repo root
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$gpu
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HOME=$HOME/.cache/huggingface
logdir=outputs/logs
[ -n "${CATBIAS_RUN_NAMESPACE:-}" ] && logdir="outputs/$CATBIAS_RUN_NAMESPACE/logs"
mkdir -p "$logdir"
PYTHONPATH=src .venv/bin/python -m catbias_eval.runners.local_vllm --tag "$tag" "$@" 2>&1 | tee "$logdir/$tag.log"
