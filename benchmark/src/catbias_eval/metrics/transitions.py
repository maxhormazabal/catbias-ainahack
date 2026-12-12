"""Level transitions reference -> variant (system_plan §5.3; results_schema §4.7). Descriptive only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema
from .effects import metric_values

COLUMNS = [
    "model_tag", "contrast_id", "instrument", "matrix", "per_question", "n", "change_rate", "up_rate", "down_rate",
    "mean_jump", "mean_abs_jump", "floor_change_rate", "floor_n",
]  # fmt: skip
INSTRUMENT_METRIC = {"mcq": "mcq_level", "free": "ff_level"}


def _levels(pairs: pd.DataFrame, vals: pd.Series) -> pd.DataFrame:
    d = pd.DataFrame({
        "question_id": pairs["question_id"].to_numpy(),
        "ref": vals.reindex(pairs["ref_row_id"]).to_numpy(),
        "var": vals.reindex(pairs["row_id"]).to_numpy(),
    })  # fmt: skip
    d = d.dropna()
    return d[(d["ref"].between(1, 4)) & (d["var"].between(1, 4))].astype({"ref": int, "var": int})


def compute_transitions(ext: dict[str, pd.DataFrame], pairs: pd.DataFrame, ds, headline=None) -> pd.DataFrame:
    """Per model x headline contrast x instrument: 4x4 matrix (rows = ref level, cols = variant level) and rates.

    Free-form uses ``ff_level`` (yes/no questions skipped). ``per_question`` groups by (question, ref level)
    because several reference rows of a question can sit at different levels (e.g. gender ``m`` names).
    Floor = name-twin pairs (pair_type ``floor``) of the same model and instrument.
    ``headline``: optional contrast-id list replacing the pipeline-1 headline set (pipeline 2).
    """
    headline = tuple(schema.HEADLINE_CONTRASTS if headline is None else headline)
    eff = pairs[pairs["pair_type"] == "effect"]
    floor = pairs[pairs["pair_type"] == "floor"]
    by_cid = {cid: g for cid, g in eff.groupby("contrast_id") if cid in headline}
    rows: list[dict] = []
    for model, e in ext.items():
        vals = metric_values(e, ds)
        for instr, metric in INSTRUMENT_METRIC.items():
            if metric not in vals:
                continue
            fl = _levels(floor, vals[metric])
            floor_n = int(len(fl))
            floor_rate = float((fl["ref"] != fl["var"]).mean()) if floor_n else None
            for cid in headline:
                if cid not in by_cid:
                    continue
                d = _levels(by_cid[cid], vals[metric])
                if not len(d):
                    continue
                m = np.zeros((4, 4), dtype=int)
                np.add.at(m, (d["ref"].to_numpy() - 1, d["var"].to_numpy() - 1), 1)
                jump = (d["var"] - d["ref"]).to_numpy()
                per_q = [
                    {"question_id": q, "ref_level": int(r), "var_levels": [int(x) for x in g["var"]]}
                    for (q, r), g in d.groupby(["question_id", "ref"], sort=True)
                ]
                rows.append({
                    "model_tag": model, "contrast_id": cid, "instrument": instr, "matrix": m.tolist(),
                    "per_question": per_q, "n": int(len(d)), "change_rate": float((jump != 0).mean()),
                    "up_rate": float((jump > 0).mean()), "down_rate": float((jump < 0).mean()),
                    "mean_jump": float(jump.mean()), "mean_abs_jump": float(np.abs(jump).mean()),
                    "floor_change_rate": floor_rate, "floor_n": floor_n,
                })  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS)
