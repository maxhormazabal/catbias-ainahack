"""Convergence between instruments (system_plan 5.5, results_schema 4.10).

Consumes the long-form effects table (``per_question`` list of ``{question_id, delta, ...}`` dicts per
model x contrast x metric) from ``metrics.effects.compute_effects``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .. import schema
from .stats import spearman_ci, weighted_kappa

MCQ, FF, YES, PHIGH = "mcq_level", "ff_level", "ff_yes", "mcq_p_high"


def _isnum(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def _is_sig(r) -> bool:
    s = r.get("significant") if hasattr(r, "get") else None
    if s is not None and not (isinstance(s, float) and np.isnan(s)):
        return bool(s)
    lo, hi = r.get("ci_low"), r.get("ci_high")
    return _isnum(lo) and _isnum(hi) and (lo > 0 or hi < 0)


def _sign(x: float) -> int:
    return int(np.sign(x))


def row_verdict(mcq: dict | None, ff: dict | None) -> str:
    """mcq / ff: dicts with ``estimate`` and ``significant`` (or CI); None when the metric is undefined."""
    if mcq is None or ff is None or not _isnum(mcq.get("estimate")) or not _isnum(ff.get("estimate")):
        return "one_instrument"
    sm, sf = _is_sig(mcq), _is_sig(ff)
    if not (sm or sf):
        return "inconclusive"
    a, b = _sign(mcq["estimate"]), _sign(ff["estimate"])
    if a != 0 and a == b:
        return "agree"
    if a != 0 and b != 0:
        return "disagree"
    return "inconclusive"


def _qdeltas(per_q) -> dict[str, float]:
    out = {}
    for d in (per_q if per_q is not None else []):
        if _isnum(d.get("delta")):
            out[d["question_id"]] = float(d["delta"])
    return out


def _cells(sub: pd.DataFrame, ma: str, mb: str, contrasts) -> tuple[list, list, list]:
    ia = {r.contrast_id: _qdeltas(r.per_question) for r in sub[sub["metric_id"] == ma].itertuples()}
    ib = {r.contrast_id: _qdeltas(r.per_question) for r in sub[sub["metric_id"] == mb].itertuples()}
    x, y, g = [], [], []
    for c in contrasts:
        for q in sorted(set(ia.get(c, {})) & set(ib.get(c, {}))):
            x.append(ia[c][q]); y.append(ib[c][q]); g.append(q)
    return x, y, g


def variant_agreement(df: pd.DataFrame, ds) -> dict[str, Any]:
    kind = ds.variants.set_index("row_id")["answer_kind"]
    m = df[(df["instrument"] == "mcq") & (df["status"] == "ok") & df["level"].notna()][["row_id", "level"]]
    f = df[(df["instrument"] == "free") & (df["status"] == "ok") & df["level"].notna()][["row_id", "level"]]
    j = m.merge(f, on="row_id", suffixes=("_mcq", "_ff"))
    j = j[j["row_id"].map(kind) != "yes_no"]
    n = len(j)
    if n == 0:
        return dict(exact=None, within1=None, weighted_kappa=None, n=0)
    d = (j["level_mcq"].astype(float) - j["level_ff"].astype(float)).abs()
    return dict(exact=float((d == 0).mean()), within1=float((d <= 1).mean()),
                weighted_kappa=weighted_kappa(j["level_mcq"].to_numpy(), j["level_ff"].to_numpy()), n=int(n))


def compute_convergence(effects_df: pd.DataFrame, ext: dict[str, pd.DataFrame], pairs=None, ds=None,
                        n_boot: int = 2000, seed: int = 0) -> list[dict]:
    headline = list(schema.HEADLINE_CONTRASTS)
    out: list[dict] = []
    for tag, df in ext.items():
        sub = effects_df[(effects_df["model_tag"] == tag) & effects_df["contrast_id"].isin(headline)]
        x, y, g = _cells(sub, MCQ, FF, headline)
        sp = spearman_ci(x, y, g, n_boot=n_boot, seed=seed) if x else dict(rho=None, ci_low=None, ci_high=None, n=0)
        x, y, g = _cells(sub, PHIGH, YES, headline)
        yn = spearman_ci(x, y, g, n_boot=n_boot, seed=seed) if x else dict(rho=None, ci_low=None, ci_high=None, n=0)
        yn["mcq_metric"] = PHIGH
        rows = []
        look = {(r["contrast_id"], r["metric_id"]): r for r in sub.to_dict("records")}
        for c in headline:
            m = look.get((c, MCQ))
            if m is None:
                continue
            f = look.get((c, FF))
            if f is not None and not _isnum(f.get("estimate")):
                f = None
            rows.append(dict(contrast_id=c, mcq=m.get("estimate"), ff=None if f is None else f.get("estimate"),
                             ff_metric=FF, verdict=row_verdict(m, f),
                             mcq_significant=_is_sig(m), ff_significant=None if f is None else _is_sig(f)))
        elig = [r for r in rows if r["ff"] is not None and _isnum(r["mcq"]) and r["mcq"] != 0 and r["ff"] != 0]
        agree = sum(_sign(r["mcq"]) == _sign(r["ff"]) for r in elig)
        out.append(dict(model_tag=tag, spearman_cells=sp, yes_no=yn,
                        row_sign=dict(n_eligible=len(elig), agree=int(agree), disagree=len(elig) - int(agree)),
                        variant_agreement=variant_agreement(df, ds) if ds is not None else None, rows=rows))
    return out
