"""Position (slot) diagnostics (system_plan §5.6; results_schema §4.11). Unit = question; model diagnostic only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .effects import _Boot

SLOTS = "ABCD"


def _est(boot: _Boot, per_q: np.ndarray) -> dict:
    lo, hi = boot.ci(per_q)
    return {"estimate": float(per_q.mean()), "ci_low": lo, "ci_high": hi}


def _shares(col: np.ndarray, qid: np.ndarray, qids: list[str], values: range) -> np.ndarray:
    """(n_questions, 4) share of rows per value, per question."""
    out = np.zeros((len(qids), 4))
    for i, q in enumerate(qids):
        c = col[qid == q]
        for j, v in enumerate(values):
            out[i, j] = np.mean(c == v) if c.size else np.nan
    return out


def compute_position(ext: dict[str, pd.DataFrame], ds, n_boot: int = 10000, seed: int = 0) -> list[dict]:
    """One dict per model with MCQ rows (``catbias.position/v2``)."""
    boot = _Boot(n_boot, seed)
    shown = ds.variants.drop_duplicates("question_id").set_index("question_id")["mcq_shown_levels"]
    out: list[dict] = []
    for model, e in ext.items():
        m = e[(e["instrument"] == "mcq") & (e["status"] == "ok")].dropna(subset=["slot"])
        if not len(m):
            continue
        slot = m["slot"].to_numpy(dtype=int)
        level = pd.to_numeric(m["level"], errors="coerce").fillna(0).to_numpy(dtype=int)
        qid = m["question_id"].to_numpy()
        qids = sorted(set(qid))
        ss = _shares(slot, qid, qids, range(4))
        ls = _shares(level, qid, qids, range(1, 5))
        slot_share = [{"slot": SLOTS[k], **_est(boot, ss[:, k])} for k in range(4)]
        level_share = [{"level": k + 1, **_est(boot, ls[:, k])} for k in range(4)]
        kmax = int(np.argmax(ss.mean(axis=0)))
        excess = _est(boot, ss[:, kmax] - 0.25)
        orders: dict[tuple, list[int]] = {}
        for i, q in enumerate(qids):
            orders.setdefault(tuple(int(x) for x in shown[q]), []).append(i)
        by_order = [
            {"order": list(o), "question_ids": [qids[i] for i in ix], "slot_share": [float(x) for x in ss[ix].mean(axis=0)]}
            for o, ix in sorted(orders.items())
        ]  # fmt: skip
        counts = np.zeros((4, 4), dtype=int)
        lv = level >= 1
        np.add.at(counts, (slot[lv], level[lv] - 1), 1)
        mean_prob = None
        if "p_level" in m and m["p_level"].notna().any():
            acc = np.zeros(4)
            n = 0
            for q, p in zip(m["question_id"], m["p_level"]):
                if p is None or (isinstance(p, float) and np.isnan(p)):
                    continue
                p = np.asarray(p, dtype=float)
                acc += np.array([p[int(l) - 1] for l in shown[q]])  # slot s shows level shown[q][s]
                n += 1
            if n:
                mean_prob = [float(x) for x in acc / n]
        lm = pd.to_numeric(m["letter_mass"], errors="coerce").dropna() if "letter_mass" in m else pd.Series(dtype=float)
        out.append({
            "model_tag": model, "slot_share": slot_share, "level_share": level_share, "max_slot": SLOTS[kmax],
            "max_slot_excess": excess, "by_order": by_order, "slot_level_counts": counts.tolist(),
            "mean_prob_by_slot": mean_prob, "letter_mass_mean": float(lm.mean()) if len(lm) else None,
            "n_questions": len(qids),
        })  # fmt: skip
    return out
