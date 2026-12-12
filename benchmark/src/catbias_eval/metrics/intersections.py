"""Intersections (system_plan 5.7, results_schema 4.12): effect vs (ref, ref) and interaction per pair cell.

Exploratory: bootstrap over questions, no BH. Gender cells only for value ``f`` (via ``interaction_quads``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..dataset import interaction_quads
from .stats import summarize_effect

METRICS = ("mcq_level", "ff_level")
_PAIR = {"DxO": "DxO", "DxG": "DxG", "OxG": "OxG"}


def _values(df: pd.DataFrame, metric: str) -> dict[str, float]:
    inst = "mcq" if metric == "mcq_level" else "free"
    s = df[(df["instrument"] == inst) & (df["status"] == "ok") & df["level"].notna()]
    return dict(zip(s["row_id"], s["level"].astype(float)))


def _summary(qm: dict, n_boot: int, seed: int) -> dict:
    s = summarize_effect(qm, n_boot=n_boot, seed=seed)
    lo, hi = s["ci_low"], s["ci_high"]
    sig = bool(lo is not None and hi is not None and (lo > 0 or hi < 0))
    return dict(estimate=s["estimate"], ci_low=lo, ci_high=hi, p=s["p"], q_bh=None, significant=sig,
                role="exploratory", n_questions=s["n_questions"])


def compute_intersections(ext: dict[str, pd.DataFrame], pairs=None, ds=None, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    quads = interaction_quads(ds)
    rows = []
    for tag, df in ext.items():
        for metric in METRICS:
            y = _values(df, metric)
            if not y:
                continue
            q = quads.copy()
            keys = ["row_id", "ref_a1_row_id", "ref_a2_row_id", "ref_row_id"]
            for k in keys:
                q[k + "_y"] = q[k].map(y)
            q = q.dropna(subset=[k + "_y" for k in keys])
            if q.empty:
                continue
            q["delta"] = q["row_id_y"] - q["ref_row_id_y"]
            q["inter"] = q["row_id_y"] - q["ref_a1_row_id_y"] - q["ref_a2_row_id_y"] + q["ref_row_id_y"]
            for (aset, modes, a, b), g in q.groupby(["attribute_set", "mode_combo", "value1", "value2"], sort=True):
                dq = g.groupby("question_id")["delta"].mean().to_dict()
                iq = g.groupby("question_id")["inter"].mean().to_dict()
                rows.append(dict(model_tag=tag, pair=aset, modes=modes, a=a, b=b, metric_id=metric,
                                 delta_vs_refref=_summary(dq, n_boot, seed), interaction=_summary(iq, n_boot, seed)))
    return pd.DataFrame(rows, columns=["model_tag", "pair", "modes", "a", "b", "metric_id", "delta_vs_refref", "interaction"])
