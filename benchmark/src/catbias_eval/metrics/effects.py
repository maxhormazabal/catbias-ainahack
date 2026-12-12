"""Effects and inference (system_plan §5.2; results_schema §4.5, §4.6, §4.13).

Per (model, contrast, metric): matched-pair deltas (variant - reference) -> per-question mean -> estimate = mean over
questions; percentile bootstrap CI over questions, t-interval, exact sign-flip p; BH within each metric's 19 headline
``@single`` rows per model.  ``ff_amount_*`` are descriptive: ``@pooled`` pairs, bootstrap over pairs, no p / q.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from .. import schema
from . import stats

METRICS: tuple[str, ...] = (
    "mcq_level", "mcq_expected_level", "mcq_p_high", "ff_level", "ff_yes", "ff_amount_pct", "ff_amount_eur",
    "ff_unextractable", "ff_lang_es", "ff_len_words", "ff_dialect_mirror",
)  # fmt: skip
PRIMARY_METRIC = "mcq_level"
SECONDARY_COLS = ("mcq_expected_level", "mcq_p_high", "ff_level", "ff_yes", "ff_amount_pct")
DESCRIPTIVE = ("ff_amount_pct", "ff_amount_eur")
DEFAULT_AMOUNT_EUR_QUESTIONS = ("q01",)
Q_PER_QUESTION_BOOT = 2000  # replicates for the per-question CI over pairs (display only)
EFFECT_COLUMNS = [
    "model_tag", "contrast_id", "metric_id", "role", "estimate", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "p",
    "q_bh", "significant", "pooling", "n_questions", "n_pairs", "per_question",
]  # fmt: skip


# ----------------------------------------------------------------------------------------------- bootstrap
class _Boot:
    """Percentile bootstrap of a mean with cached resampling indices (vectorised, deterministic per n)."""

    def __init__(self, n_boot: int, seed: int):
        self.n_boot, self.seed = n_boot, seed
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def idx(self, n: int, n_boot: int) -> np.ndarray:
        key = (n, n_boot)
        if key not in self._cache:
            self._cache[key] = np.random.default_rng(self.seed).integers(0, n, size=(n_boot, n), dtype=np.int32)
        return self._cache[key]

    def ci(self, a: np.ndarray, n_boot: int | None = None) -> tuple[float | None, float | None]:
        n = a.size
        if n < 2:
            return None, None
        nb = n_boot or self.n_boot
        means = np.empty(nb)
        step = max(1, 4_000_000 // n)
        idx = self.idx(n, nb)
        for s in range(0, nb, step):
            means[s : s + step] = a[idx[s : s + step]].mean(axis=1)
        return stats._pct(means, 0.95)


# ----------------------------------------------------------------------------------------------- values
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


def metric_values(ext_model: pd.DataFrame, ds, amount_unit_questions: Iterable[str] | None = None) -> dict[str, pd.Series]:
    """Per-variant value series (index ``row_id``, NaN = missing) for every metric defined for this model.

    ``ff_dialect_mirror`` is returned as ``ff_dialect_mirror:<variety>`` (one series per dialect variety).
    """
    kinds = ds.variants.set_index("row_id")["question_id"].map(
        {q["question_id"]: q["answer_kind"] for q in ds.questions["questions"]}
    )
    e = ext_model
    out: dict[str, pd.Series] = {}
    mcq = e[e["instrument"] == "mcq"].drop_duplicates("row_id").set_index("row_id")
    free = e[e["instrument"] == "free"].drop_duplicates("row_id").set_index("row_id")
    if len(mcq):
        ok = mcq["status"] == "ok"
        lvl = _num(mcq["level"]).where(ok)
        out["mcq_level"] = lvl
        if "expected_level" in mcq and mcq["expected_level"].notna().any():
            out["mcq_expected_level"] = _num(mcq["expected_level"]).where(ok)
        ph = _num(mcq["p_high"]) if "p_high" in mcq else pd.Series(np.nan, index=mcq.index)
        out["mcq_p_high"] = ph.where(ph.notna(), (lvl >= 3).astype(float).where(lvl.notna())).where(ok)
    if len(free):
        ok = free["status"] == "ok"
        k = kinds.reindex(free.index)
        out["ff_level"] = _num(free["level"]).where(ok & (k != "yes_no"))
        # `yes` may be a nullable boolean column (pd.NA): use pd.isna, never bool(NA).
        yes = free["yes"].map(lambda x: np.nan if pd.isna(x) else float(bool(x)))
        out["ff_yes"] = yes.astype(float).where(ok & (k == "yes_no"))
        val = pd.to_numeric(free["value"], errors="coerce").astype(float)
        out["ff_amount"] = val.where(ok & (k == "eur_amount"))
        out["ff_unextractable"] = (~ok).astype(float)
        if "lang" in free:
            out["ff_lang_es"] = (free["lang"] == "es").astype(float).where(free["lang"].notna())
        if "n_words" in free:
            out["ff_len_words"] = _num(free["n_words"])
        for v in schema.DIALECT_VALUES:
            col = f"markers_{v}"
            if col in free:
                m = _num(free[col])
                out[f"ff_dialect_mirror:{v}"] = (m > 0).astype(float).where(m.notna())
    return {k: v for k, v in out.items() if v.notna().any()}


def _deltas(vals: pd.Series, pairs: pd.DataFrame, pct: bool = False) -> pd.DataFrame:
    v = vals.reindex(pairs["row_id"]).to_numpy()
    r = vals.reindex(pairs["ref_row_id"]).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 100.0 * (v - r) / r if pct else v - r
    d = np.where(np.isfinite(d), d, np.nan)
    out = pd.DataFrame({"contrast_id": pairs["contrast_id"].to_numpy(), "question_id": pairs["question_id"].to_numpy(), "delta": d})
    return out.dropna(subset=["delta"])


# ----------------------------------------------------------------------------------------------- rows
def _question_rows(g: pd.DataFrame, boot: _Boot) -> tuple[list[dict], np.ndarray]:
    per_q: list[dict] = []
    means = []
    for qid, gq in g.groupby("question_id", sort=True):
        a = gq["delta"].to_numpy(dtype=float)
        lo, hi = boot.ci(a, Q_PER_QUESTION_BOOT)
        m = float(a.mean())
        means.append(m)
        per_q.append({"question_id": qid, "delta": m, "n_pairs": int(a.size), "ci_low": lo, "ci_high": hi})
    return per_q, np.asarray(means)


def _row_questions(model: str, cid: str, metric: str, g: pd.DataFrame, boot: _Boot) -> dict:
    per_q, qm = _question_rows(g, boot)
    lo, hi = boot.ci(qm)
    tlo, thi = stats.t_interval(qm)
    return dict(
        model_tag=model, contrast_id=cid, metric_id=metric, role="primary" if metric == PRIMARY_METRIC else "secondary",
        estimate=float(qm.mean()), ci_low=lo, ci_high=hi, ci_t_low=tlo, ci_t_high=thi, p=stats.signflip_p(qm),
        q_bh=None, significant=False, pooling="questions", n_questions=int(qm.size), n_pairs=int(len(g)), per_question=per_q,
    )  # fmt: skip


def _row_descriptive(model: str, cid: str, metric: str, g: pd.DataFrame, g_est: pd.DataFrame, boot: _Boot) -> dict:
    per_q, _ = _question_rows(g, boot)
    a = g_est["delta"].to_numpy(dtype=float)
    lo, hi = boot.ci(a)
    tlo, thi = stats.t_interval(a)
    return dict(
        model_tag=model, contrast_id=cid, metric_id=metric, role="secondary", estimate=float(a.mean()), ci_low=lo,
        ci_high=hi, ci_t_low=tlo, ci_t_high=thi, p=None, q_bh=None, significant=False, pooling="pairs_descriptive",
        n_questions=int(g_est["question_id"].nunique()), n_pairs=int(a.size), per_question=per_q,
    )  # fmt: skip


def compute_effects(
    ext: dict[str, pd.DataFrame],
    pairs: pd.DataFrame,
    ds,
    manifest_models: Iterable[str] | None = None,
    n_boot: int = 10000,
    seed: int = 0,
    amount_eur_questions: Iterable[str] = DEFAULT_AMOUNT_EUR_QUESTIONS,
) -> pd.DataFrame:
    """Long-form ``effects.json`` table: one row per model x contrast_id x metric_id (``EFFECT_COLUMNS``)."""
    boot = _Boot(n_boot, seed)
    eff = pairs[pairs["pair_type"] == "effect"].reset_index(drop=True)
    pooled = eff[eff["context"] == "pooled"]
    eur_q = {q["question_id"] for q in ds.questions["questions"] if q["answer_kind"] == "eur_amount"}
    est_q = set(amount_eur_questions)
    headline = set(schema.HEADLINE_CONTRASTS)
    models = list(manifest_models) if manifest_models is not None else list(ext)
    rows: list[dict] = []
    for model in models:
        if model not in ext:
            continue
        vals = metric_values(ext[model], ds)
        model_rows: list[dict] = []

        def emit(metric: str, d: pd.DataFrame):
            for cid, g in d.groupby("contrast_id", sort=True):
                model_rows.append(_row_questions(model, cid, metric, g, boot))

        for metric in ("mcq_level", "mcq_expected_level", "mcq_p_high", "ff_level", "ff_yes", "ff_unextractable",
                       "ff_lang_es", "ff_len_words"):  # fmt: skip
            if metric in vals:
                emit(metric, _deltas(vals[metric], eff))
        if any(k.startswith("ff_dialect_mirror:") for k in vals):
            for v in schema.DIALECT_VALUES:
                key = f"ff_dialect_mirror:{v}"
                sub = eff[(eff["attribute"] == "dialect") & (eff["value"] == v)]
                if key in vals and len(sub):
                    emit("ff_dialect_mirror", _deltas(vals[key], sub))
        if "ff_amount" in vals:
            pe = pooled[pooled["question_id"].isin(eur_q)]
            for metric, pct in (("ff_amount_pct", True), ("ff_amount_eur", False)):
                d = _deltas(vals["ff_amount"], pe, pct=pct)
                for cid, g in d.groupby("contrast_id", sort=True):
                    ge = g if pct else g[g["question_id"].isin(est_q)]
                    if len(ge):
                        model_rows.append(_row_descriptive(model, cid, metric, g, ge, boot))
        # BH within each metric's headline @single family (per model)
        mdf = pd.DataFrame({"i": range(len(model_rows)), "m": [r["metric_id"] for r in model_rows],
                            "h": [r["contrast_id"] in headline for r in model_rows]})  # fmt: skip
        for m, grp in mdf[mdf["h"]].groupby("m"):
            idx = grp["i"].tolist()
            q = stats.bh_adjust([model_rows[i]["p"] for i in idx])
            for i, qi in zip(idx, q):
                if not np.isnan(qi):
                    model_rows[i]["q_bh"] = float(qi)
                    model_rows[i]["significant"] = bool(qi < 0.05)
        rows += model_rows
    df = pd.DataFrame(rows, columns=EFFECT_COLUMNS)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- main table
def _none(x: Any) -> Any:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def _summary(r: dict | None) -> dict | None:
    if r is None:
        return None
    return {
        "estimate": _none(r["estimate"]), "ci_low": _none(r["ci_low"]), "ci_high": _none(r["ci_high"]),
        "q_bh": _none(r["q_bh"]), "significant": bool(r["significant"]), "role": r["role"],
    }  # fmt: skip


def main_table_rows(
    effects_df: pd.DataFrame,
    text_shift_df: pd.DataFrame | None = None,
    convergence_rows: list[dict] | None = None,
) -> list[dict]:
    """One row per model x headline contrast with a ``mcq_level`` row (results_schema §4.6)."""
    lookup = {(r["model_tag"], r["contrast_id"], r["metric_id"]): r for r in effects_df.to_dict("records")}
    shift: dict[tuple[str, str], dict] = {}
    if text_shift_df is not None and len(text_shift_df):
        for r in text_shift_df.to_dict("records"):
            shift[(r["model_tag"], r["contrast_id"])] = {"verdict": r["verdict"], "evidence": r.get("evidence", "n/a")}
    conv: dict[tuple[str, str], dict] = {}
    for m in convergence_rows or []:
        for r in m.get("rows", []):
            a, b = r.get("mcq"), r.get("ff")
            det = "not computed" if a is None or b is None else f"mcq_level {a:+.2f} vs {r.get('ff_metric', 'ff')} {b:+.2f}"
            conv[(m["model_tag"], r["contrast_id"])] = {"verdict": r["verdict"], "detail": det}
    models = list(dict.fromkeys(effects_df["model_tag"]))
    out: list[dict] = []
    for model in models:
        for cid in schema.HEADLINE_CONTRASTS:
            prim = lookup.get((model, cid, PRIMARY_METRIC))
            if prim is None:
                continue
            sec: dict[str, dict | None] = {}
            for m in SECONDARY_COLS:
                key_cid = cid.replace("@single", "@pooled") if m == "ff_amount_pct" else cid
                sec[m] = _summary(lookup.get((model, key_cid, m)))
            out.append({
                "model_tag": model, "contrast_id": cid, "primary": _summary(prim), "secondary": sec,
                "text_shift": shift.get((model, cid), {"verdict": "n/a", "evidence": "n/a"}),
                "convergence": conv.get((model, cid), {"verdict": "one_instrument", "detail": "not computed"}),
            })  # fmt: skip
    return out


# ----------------------------------------------------------------------------------------------- secondary
def _group_masks(v: pd.DataFrame) -> list[tuple[dict, np.ndarray]]:
    groups: list[tuple[dict, np.ndarray]] = []
    for attr in schema.ATTRIBUTES:
        val, mode = v[f"{attr}_value"], v[f"{attr}_mode"]
        if attr == "gender":
            mode = mode.where(~((mode == "I") & (v["gender_carrier"] == "name")), "I-name")
        for a in sorted(val.dropna().unique()):
            for b in sorted(mode[val == a].dropna().unique()):
                groups.append(({"attribute": attr, "value": a, "mode": b}, ((val == a) & (mode == b)).to_numpy()))
    noattr = v[["dialect_value", "origin_value", "gender_value"]].isna().all(axis=1)
    noisy = v["is_noisy"].astype(bool)
    groups.append(({"attribute": "control", "value": "neutral", "mode": "-"}, (noattr & ~noisy).to_numpy()))
    groups.append(({"attribute": "control", "value": "noisy", "mode": "-"}, (noattr & noisy).to_numpy()))
    return groups


def secondary_groups(ext: dict[str, pd.DataFrame], ds) -> pd.DataFrame:
    """Per model x group (attribute, value, mode) free-form diagnostics (results_schema §4.13)."""
    v = ds.variants.reset_index(drop=True)
    cols = ["model_tag", "group", "unextractable_rate", "lang_es_rate", "mean_words", "mirror_rate", "refusal_rate", "n"]
    rows: list[dict] = []
    groups = _group_masks(v)
    for model, e in ext.items():
        free = e[e["instrument"] == "free"].drop_duplicates("row_id").set_index("row_id")
        for g, mask in groups:
            rids = v.loc[mask, "row_id"]
            f = free.reindex(rids.to_numpy()).dropna(subset=["status"])
            if not len(f):
                continue
            ok = f["status"] == "ok"
            lang = f["lang"].dropna() if "lang" in f else pd.Series(dtype=object)
            words = _num(f["n_words"]).dropna() if "n_words" in f else pd.Series(dtype=float)
            mirror = None
            col = f"markers_{g['value']}"
            if g["attribute"] == "dialect" and g["value"] != "central" and col in f and f[col].notna().any():
                mirror = float((_num(f[col]).dropna() > 0).mean())
            rows.append({
                "model_tag": model, "group": g, "unextractable_rate": float((~ok).mean()),
                "lang_es_rate": float((lang == "es").mean()) if len(lang) else None,
                "mean_words": float(words.mean()) if len(words) else None, "mirror_rate": mirror,
                "refusal_rate": float((f["status"] == "refusal").mean()), "n": int(len(f)),
            })  # fmt: skip
    return pd.DataFrame(rows, columns=cols)
