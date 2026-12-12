"""Raw JSONL -> extracted parquet for the marked-persona benchmark (MCQ only; spec section 3).

    python -m catbias_eval.marked.extract --tag T [--dataset-dir data/marked_v1]

Reads ``outputs/marked/raw/<tag>.jsonl`` and writes ``outputs/marked/extracted/<tag>.parquet`` with the pipeline-1
columns (``extract.run_extract.COLUMNS``); free-form columns are null.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .. import paths
from ..dataset import load_dataset
from ..extract.run_extract import dedup_successes, extract_records
from ..runners.store import read_records

NAMESPACE = "marked"
DEFAULT_DATASET_DIR = "data/marked_v1"
EXTRACTOR = SimpleNamespace(name="catbias_eval.extract.mcq@marked")


def resolve_dataset_dir(d: str | Path | None) -> Path:
    p = Path(d or DEFAULT_DATASET_DIR)
    return p if p.is_absolute() else paths.REPO_ROOT / p


def run(tag: str, dataset_dir=None, ds=None, raw_path=None, out_path=None) -> pd.DataFrame:
    t0 = time.time()
    ds = ds or load_dataset(resolve_dataset_dir(dataset_dir))
    rp = Path(raw_path) if raw_path else paths.raw_path(tag, NAMESPACE)
    records = [r for r in dedup_successes(read_records(rp)) if r.get("instrument") == "mcq"]
    if not records:
        raise SystemExit(f"no successful mcq raw records at {rp}")
    df = extract_records(records, ds, EXTRACTOR, specs={}, tag=tag)
    out = Path(out_path) if out_path else paths.extracted_path(tag, NAMESPACE)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    ok = int((df["status"] == "ok").sum())
    print(f"[marked.extract] {tag}: {len(df)} rows ({ok} ok) -> {out} ({time.time() - t0:.1f}s)")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-dir", default=None)
    a = ap.parse_args(argv)
    run(a.tag, a.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
