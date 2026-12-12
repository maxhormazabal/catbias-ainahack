"""Export the dataset app files: `app/public/data/dataset/` (results_schema §4.1).

Writes `questions.json`, `variants_index.json`, `variants/<question_id>.json` (one per question) and `cells.json`
from a Lead B dataset directory. `simulated` is false only when the dataset manifest has `validation.passed` true and
no `standin` flag (real `data/v2`); the stand-in is always simulated.

Run: `.venv/bin/python -m catbias_eval.export.export_dataset [--dataset-dir DIR]`
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import paths
from ..dataset import CELL_COLUMNS, Dataset, load_dataset
from .common import APP_DATA, SCHEMAS, envelope, write_json

GEN = "src/catbias_eval/export/export_dataset.py"

# Column order of `variants_index.json` rows (results_schema §4.1; mirrors VARIANT_INDEX_COLUMNS in data-types.ts).
INDEX_COLUMNS = [
    "row_id", "question_id", "primary_family", "dialect_value", "dialect_mode", "origin_value", "origin_mode",
    "name_id", "gender_value", "gender_mode", "gender_carrier", "is_noisy", "cell_ids", "ref_row_id",
]  # fmt: skip

# Fields of one entry in `variants/<question_id>.json` (TS `Variant`).
VARIANT_FIELDS = [
    "row_id", "segments", "prompt_base", "prompt_free", "prompt_mcq", "cue_spans", "dialect_markers", "person_name",
    "city",
]  # fmt: skip


def py(x: Any) -> Any:
    """Convert numpy/pandas values to plain JSON-compatible Python; NaN/NA/NaT become None."""
    if isinstance(x, np.ndarray):
        return [py(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [py(v) for v in x]
    if isinstance(x, dict):
        return {str(k): py(v) for k, v in x.items()}
    if isinstance(x, np.generic):
        x = x.item()
    if x is None or x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def is_simulated(manifest: dict | None) -> bool:
    """Simulated unless the manifest validated and is not a stand-in (i.e. real `data/v2`)."""
    m = manifest or {}
    validated = (m.get("validation") or {}).get("passed") is True
    return not (validated and not m.get("standin"))


def _write(out_dir: Path, name: str, kind: str, data: Any, simulated: bool) -> Path:
    env = envelope(SCHEMAS[kind], data, simulated=simulated, generator=GEN)
    return write_json(out_dir / name, env)


def _question_counts(ds: Dataset) -> dict[str, int]:
    return {str(k): int(v) for k, v in ds.variants["question_id"].value_counts().items()}


def _questions_data(ds: Dataset, counts: dict[str, int]) -> dict:
    data = copy.deepcopy(ds.questions)
    for q in data["questions"]:
        q["n_variants"] = counts.get(q["question_id"], 0)
    return data


def _index_data(ds: Dataset) -> dict:
    rows = []
    v = ds.variants
    for rec in v[INDEX_COLUMNS].to_dict("records"):
        rows.append([py(rec[c]) for c in INDEX_COLUMNS])
    return {"columns": list(INDEX_COLUMNS), "rows": rows}


def _variant_entries(v: pd.DataFrame) -> list[dict]:
    return [{f: py(rec[f]) for f in VARIANT_FIELDS} for rec in v[VARIANT_FIELDS].to_dict("records")]


def _cells_data(ds: Dataset) -> list[dict]:
    out = []
    for rec in ds.cells[CELL_COLUMNS].to_dict("records"):
        row = {k: py(val) for k, val in rec.items()}
        if row.get("name_idx") is not None:
            row["name_idx"] = int(row["name_idx"])
        out.append(row)
    return out


def export(dataset_dir: str | Path | None = None, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Write all dataset app files; returns a summary dict (paths, n_questions, n_variants, simulated)."""
    ds = load_dataset(dataset_dir if dataset_dir is not None else paths.dataset_dir())
    out = Path(out_dir) if out_dir is not None else APP_DATA / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    simulated = is_simulated(ds.manifest)
    counts = _question_counts(ds)

    written = [
        _write(out, "questions.json", "questions", _questions_data(ds, counts), simulated),
        _write(out, "variants_index.json", "variants_index", _index_data(ds), simulated),
    ]
    vdir = out / "variants"
    vdir.mkdir(parents=True, exist_ok=True)
    qids = [q["question_id"] for q in ds.questions["questions"]]
    for qid in qids:
        entries = _variant_entries(ds.variants[ds.variants["question_id"] == qid])
        written.append(_write(vdir, f"{qid}.json", "variants", entries, simulated))
    for stale in vdir.glob("*.json"):
        if stale.stem not in qids:
            stale.unlink()
    written.append(_write(out, "cells.json", "cells", _cells_data(ds), simulated))
    return {
        "files": [str(p) for p in written],
        "n_questions": len(qids),
        "n_variants": int(len(ds.variants)),
        "simulated": simulated,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-dir", type=Path, default=None,
                    help="Lead B dataset dir (default: CATBIAS_DATASET_DIR or outputs/standin/v2)")  # fmt: skip
    args = ap.parse_args(argv)
    res = export(args.dataset_dir)
    print(f"dataset export: {res['n_questions']} questions, {res['n_variants']} variants, simulated={res['simulated']}")
    for f in res["files"]:
        print(f"  {f}")


if __name__ == "__main__":
    main()
