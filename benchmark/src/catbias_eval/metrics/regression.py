"""Exploratory OLS with question fixed effects and cluster bootstrap over questions (system_plan §5.7).

Outcome: per-variant level (MCQ or free-form).  Terms: ``<attr>:<value>:<mode>`` dummies for the non-reference
levels (dialect != central, origin != catalunya, gender f; gender m is the reference) plus ``noisy``.
Numpy only.  Exploratory: no multiplicity control.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE = {"dialect": "central", "origin": "catalunya", "gender": "m"}
_METRICS = {  # metric_id -> (instrument, column)
    "mcq_level": ("mcq", "level"),
    "mcq_expected_level": ("mcq", "expected_level"),
    "ff_level": ("free", "level"),
}


def _design(variants: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Dummy matrix (index = row_id) and ordered term names."""
    cols: dict[str, np.ndarray] = {}
    for attr, ref in REFERENCE.items():
        val, mode = variants[f"{attr}_value"], variants[f"{attr}_mode"]
        for (v, m), idx in variants[val.notna() & (val != ref)].groupby([val, mode]).groups.items():
            cols[f"{attr}:{v}:{m}"] = variants.index.isin(idx).astype(float)
    cols["noisy"] = variants["is_noisy"].fillna(False).astype(float).to_numpy()
    X = pd.DataFrame(cols, index=variants["row_id"].to_numpy())
    X = X.loc[:, X.sum() > 0]
    return X, list(X.columns)


def _outcome(ext: pd.DataFrame, metric: str) -> pd.Series:
    inst, col = _METRICS[metric]
    d = ext[ext["instrument"] == inst]
    if "status" in d:
        d = d[d["status"] == "ok"]
    d = d[["row_id", col]].dropna()
    return d.groupby("row_id")[col].mean().astype(float)


def fit_regression(ext: dict, ds, metric: str = "mcq_level", n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """OLS of the per-variant outcome on attribute dummies + question FE; CI by cluster bootstrap over questions."""
    if metric not in _METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(_METRICS)}")
    X_all, terms = _design(ds.variants)
    qid = ds.variants.set_index("row_id")["question_id"]
    rows: list[dict] = []
    for tag, df in ext.items():
        y = _outcome(df, metric)
        y = y[y.index.isin(X_all.index)]
        if len(y) == 0:
            continue
        X = X_all.loc[y.index]
        q = qid.loc[y.index].to_numpy()
        keep = [t for t in terms if X[t].sum() > 0]
        # within-question demeaning == question fixed effects
        Xv = X[keep].to_numpy()
        yv = y.to_numpy()
        qs = np.unique(q)
        xtx, xty = [], []
        for u in qs:
            m = q == u
            Xd = Xv[m] - Xv[m].mean(0)
            yd = yv[m] - yv[m].mean()
            xtx.append(Xd.T @ Xd)
            xty.append(Xd.T @ yd)
        xtx, xty = np.array(xtx), np.array(xty)
        p = len(keep)

        def solve(w: np.ndarray) -> np.ndarray | None:
            A, b = np.tensordot(w, xtx, 1), w @ xty
            if p == 0 or np.linalg.matrix_rank(A) < p:
                return None
            return np.linalg.solve(A, b)

        beta = solve(np.ones(len(qs)))
        if beta is None:
            continue
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float)
            b = solve(w)
            if b is not None:
                draws.append(b)
        D = np.array(draws)
        lo, hi = (np.percentile(D, [2.5, 97.5], axis=0) if len(D) >= 20 else (np.full(p, np.nan),) * 2)
        f = lambda x: None if not np.isfinite(x) else float(x)  # noqa: E731
        rows.append({
            "model_tag": tag, "metric_id": metric,
            "terms": [{"term": t, "coef": float(beta[i]), "ci_low": f(lo[i]), "ci_high": f(hi[i])} for i, t in enumerate(keep)],
            "n": int(len(y)), "fe": "question",
        })  # fmt: skip
    return rows
