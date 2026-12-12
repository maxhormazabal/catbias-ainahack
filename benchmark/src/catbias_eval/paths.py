"""Filesystem layout shared by all stages (results_schema "Files and owners")."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = REPO_ROOT / "outputs"
APP_DATA = REPO_ROOT.parent / "app" / "public" / "data"
DEFAULT_DATASET_DIR = OUTPUTS / "standin" / "v2"

DATASET_STEM = "catbias_v2"
VARIANTS_FILE = f"{DATASET_STEM}.parquet"
VARIANTS_JSONL = f"{DATASET_STEM}.jsonl"
CELLS_FILE = f"{DATASET_STEM}_cells.parquet"
CELLS_JSONL = f"{DATASET_STEM}_cells.jsonl"
QUESTIONS_FILE = f"{DATASET_STEM}_questions.json"
MANIFEST_FILE = f"{DATASET_STEM}_manifest.json"


def dataset_dir() -> Path:
    """Dataset directory: env ``CATBIAS_DATASET_DIR`` (relative paths are repo-relative), else the stand-in."""
    env = os.environ.get("CATBIAS_DATASET_DIR")
    if not env:
        return DEFAULT_DATASET_DIR
    p = Path(env)
    return p if p.is_absolute() else REPO_ROOT / p


def outputs_root(namespace: str | None = None) -> Path:
    """``outputs/`` or ``outputs/<namespace>/`` (pipeline 2 uses namespace "marked")."""
    return OUTPUTS / namespace if namespace else OUTPUTS


def resolve_namespace(cli: str | None = None, manifest: dict | None = None) -> str | None:
    """Run namespace: CLI flag > env CATBIAS_RUN_NAMESPACE > dataset manifest ``run_namespace`` > None.

    An explicit empty CLI value means the default namespace; it is refused when the dataset manifest
    sets a namespace (a marked dataset must never write into pipeline-1 outputs).
    """
    required = (manifest or {}).get("run_namespace") or None
    if cli is not None:
        ns = cli or None
    else:
        ns = os.environ.get("CATBIAS_RUN_NAMESPACE") or required
    if required and ns is None:
        raise SystemExit(f"dataset manifest requires run_namespace {required!r}; refusing to write to the default namespace")
    return ns


def raw_path(tag: str, namespace: str | None = None) -> Path:
    return outputs_root(namespace) / "raw" / f"{tag}.jsonl"


def dryrun_path(tag: str, namespace: str | None = None) -> Path:
    return outputs_root(namespace) / "dryrun" / f"{tag}.json"


def extracted_path(tag: str, namespace: str | None = None) -> Path:
    return outputs_root(namespace) / "extracted" / f"{tag}.parquet"


def analysis_dir(bundle: str, namespace: str | None = None) -> Path:
    return outputs_root(namespace) / "analysis" / bundle


def embeddings_dir() -> Path:
    return OUTPUTS / "embeddings"
