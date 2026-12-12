#!/usr/bin/env bash
# Download BAAI/bge-m3 (sentence-transformers subset) into the shared HF cache.
# Run from the repo root: bash src/catbias_eval/scripts/download_bge_m3.sh
set -euo pipefail

export HF_HUB_DISABLE_XET=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

# pytorch_model.bin is the only weights file in the repo (no model.safetensors),
# so it is selected; the script below fails loudly if that ever changes.
SNAP="$(.venv/bin/python -c '
import sys
from huggingface_hub import list_repo_files, snapshot_download
files = list_repo_files("BAAI/bge-m3")
has_st = "model.safetensors" in files
weights = "model.safetensors" if has_st else "pytorch_model.bin"
if weights not in files:
    sys.exit("no usable weights file found in BAAI/bge-m3")
path = snapshot_download(
    "BAAI/bge-m3",
    allow_patterns=["*.json", "*.txt", "sentencepiece.bpe.model", weights, "1_Pooling/*"],
    ignore_patterns=["onnx/*", "imgs/*", "colbert_linear.pt", "sparse_linear.pt"],
)
print(path)
' | tail -n 1)"

echo "HF_HOME=$HF_HOME"
echo "Snapshot path: $SNAP"
echo "Files in snapshot:"
find -L "$SNAP" -type f -printf '  %P\n' | sort
echo "Total size: $(du -shL "$SNAP" | cut -f1)"
