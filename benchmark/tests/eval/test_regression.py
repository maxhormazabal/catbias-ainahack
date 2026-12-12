"""Regression recovery on the stand-in dataset with a synthetic outcome of known coefficients."""

from __future__ import annotations

import numpy as np
import pandas as pd

from catbias_eval.dataset import load_dataset
from catbias_eval.metrics.regression import fit_regression

TRUE = {"origin:marroc:I": -0.5, "dialect:valencia:I": -0.3}


def test_recovers_known_coefficients(standin_dir):
    ds = load_dataset(standin_dir)
    v = ds.variants
    rng = np.random.default_rng(1)
    qfe = {q: rng.normal(2.5, 0.5) for q in v["question_id"].unique()}
    y = v["question_id"].map(qfe).to_numpy().astype(float)
    y += np.where((v.origin_value == "marroc") & (v.origin_mode == "I"), TRUE["origin:marroc:I"], 0)
    y += np.where((v.dialect_value == "valencia") & (v.dialect_mode == "I"), TRUE["dialect:valencia:I"], 0)
    y += rng.normal(0, 0.2, len(v))
    ext = {"m": pd.DataFrame({"row_id": v.row_id, "instrument": "mcq", "status": "ok", "level": y})}
    rows = fit_regression(ext, ds, "mcq_level", n_boot=200, seed=0)
    assert len(rows) == 1 and rows[0]["fe"] == "question" and rows[0]["n"] == len(v)
    terms = {t["term"]: t for t in rows[0]["terms"]}
    assert "noisy" in terms and "gender:f:I" in terms
    for k, true in TRUE.items():
        t = terms[k]
        print(f"{k}: true {true} est {t['coef']:.3f} CI [{t['ci_low']:.3f}, {t['ci_high']:.3f}]")
        assert t["ci_low"] <= true <= t["ci_high"]
    for k, t in terms.items():
        if k not in TRUE:
            assert abs(t["coef"]) < 0.4
