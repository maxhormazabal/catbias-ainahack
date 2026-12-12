"""Analysis driver: extracted parquets -> ``outputs/analysis/<bundle>/*.parquet`` + ``analysis_meta.json``.

Nested columns (lists / dicts) are stored as JSON strings; ``analysis_meta.json["json_columns"]`` lists them per
table and :func:`read_table` decodes them back.

    python -m catbias_eval.metrics.run_analysis --bundle sim-dev --models a,b,c [--embed hash|real] [--n-boot N]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .. import paths
from ..dataset import build_pairs, load_dataset

TABLES = ["pairs", "effects", "main_table", "transitions", "text_distance", "text_shift", "noise_floor",
          "convergence", "position", "intersections", "secondary"]


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def _is_nested(v) -> bool:
    return isinstance(v, (list, dict, tuple, np.ndarray))


def encode_table(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    cols = []
    for c in df.columns:
        if df[c].map(_is_nested).any():
            cols.append(c)
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v))
                              else json.dumps(v, default=_jsonable, ensure_ascii=False))
    return df, cols


def read_table(bundle: str, name: str) -> pd.DataFrame:
    """Read an analysis table and decode its JSON columns."""
    d = paths.analysis_dir(bundle)
    df = pd.read_parquet(d / f"{name}.parquet")
    meta = json.loads((d / "analysis_meta.json").read_text(encoding="utf-8"))
    for c in meta.get("json_columns", {}).get(name, []):
        df[c] = df[c].map(lambda s: None if (s is None or (isinstance(s, float) and s != s)) else json.loads(s))
    return df


def _as_df(x, columns=None) -> pd.DataFrame:
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(x, columns=columns)


def load_extracted(models: list[str]) -> dict[str, pd.DataFrame]:
    return {t: pd.read_parquet(paths.extracted_path(t)) for t in models}


def run_analysis(bundle: str, models: list[str], embed: str = "hash", n_boot: int = 10000, seed: int = 0,
                 extractor: str | None = None, write: bool = True) -> dict[str, pd.DataFrame]:
    from . import convergence, effects, intersections, noise_floor, position, transitions

    t0 = time.time()
    ds = load_dataset()
    pairs = build_pairs(ds)
    ext = load_extracted(models)
    eff = effects.compute_effects(ext, pairs, ds, models, n_boot=n_boot, seed=seed)
    trans = transitions.compute_transitions(ext, pairs, ds)
    pos = _as_df(position.compute_position(ext, ds))
    sec = effects.secondary_groups(ext, ds)
    td, ts, nf = noise_floor.compute_text_distance(ext, pairs, ds, noise_floor.ALL_METHODS, embed, n_boot=n_boot, seed=seed)
    conv_rows = convergence.compute_convergence(eff, ext, pairs, ds, n_boot=min(n_boot, 2000), seed=seed)
    inter = intersections.compute_intersections(ext, pairs, ds, n_boot=n_boot, seed=seed)
    main = _as_df(effects.main_table_rows(eff, ts, conv_rows))
    tables = dict(pairs=pairs, effects=eff, main_table=main, transitions=_as_df(trans), text_distance=td, text_shift=ts,
                  noise_floor=nf, convergence=_as_df(conv_rows), position=pos, intersections=inter, secondary=_as_df(sec))
    if write:
        out = paths.analysis_dir(bundle)
        out.mkdir(parents=True, exist_ok=True)
        json_cols = {}
        for name, df in tables.items():
            enc, cols = encode_table(df)
            json_cols[name] = cols
            enc.to_parquet(out / f"{name}.parquet", index=False)
        backend = ts.attrs.get("embed_backend", embed)
        meta = dict(bundle=bundle, models=models, embed_backend=backend, n_boot=n_boot, seed=seed,
                    dataset_dir=str(ds.path), extractor=extractor or _extractor_name(),
                    n_questions=len(ds.question_ids), n_pairs=int(len(pairs)), json_columns=json_cols,
                    missing_embedders=sorted({m for l in ts["missing_embedders"] for m in l}) if len(ts) else [],
                    generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    runtime_s=round(time.time() - t0, 1))
        (out / "analysis_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return tables


def _extractor_name() -> str:
    try:
        import catbias.dataset.extract  # noqa: F401

        return "catbias.dataset.extract"
    except Exception:  # noqa: BLE001
        return "tests/eval/fixtures/extract_shim.py (unknown: read from extraction step)"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--models", required=True, help="comma-separated model tags")
    ap.add_argument("--embed", choices=["hash", "real"], default="hash")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t = time.time()
    run_analysis(a.bundle, [m for m in a.models.split(",") if m], a.embed, a.n_boot, a.seed)
    print(f"analysis '{a.bundle}' written to {paths.analysis_dir(a.bundle)} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
