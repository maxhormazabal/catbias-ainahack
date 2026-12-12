"""Marked-persona analysis driver (spec section 3).

    python -m catbias_eval.marked.analysis --bundle B --models a,b [--dataset-dir data/marked_v1] [--n-boot N]

Reads ``outputs/marked/extracted/<tag>.parquet`` and writes ``outputs/marked/analysis/<bundle>/{pairs,effects,
dimension_effects,template_consistency,transitions,position}.parquet`` + ``analysis_meta.json`` (kind "marked").
Nested columns are JSON strings (listed in ``analysis_meta.json["json_columns"]``; use :func:`read_table`).

Dimension cells: ``estimate`` = mean over the dimension's questions of the per-question mean delta; CI and sign-flip p over
(question, template) unit means (context-minus-prompt: over (question, k) with k pairing P1-C1 and P2-C2). Exception: the
aggregate ``persona:marked-vs-unmarked`` uses question means as units (all personas share one unmarked row per question).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths, schema
from ..dataset import load_dataset
from ..metrics import effects as fx
from ..metrics import position as position_mod
from ..metrics import stats, transitions
from ..metrics.effects import _Boot, metric_values
from ..metrics.run_analysis import encode_table
from .extract import NAMESPACE, resolve_dataset_dir
from .pairs import MODE_TOKENS, PLACEMENT_TEMPLATES, TEMPLATES, base_contrast_id, build_marked_pairs

METRICS = ("mcq_level", "mcq_expected_level", "mcq_p_high")
ATTR_CONTRASTS = [("origin", v, "catalunya") for v in schema.ORIGIN_VALUES] + [
    ("dialect", v, "central") for v in schema.DIALECT_VALUES] + [("gender", "f", "m")]
PERSONA_AGG = ("persona", "marked", "unmarked")
DIM_MODES = ("all", "prompt", "context", "context-minus-prompt")
HEADLINE_IDS = tuple(f"{a}:{v}-vs-{r}:all@single" for a, v, r in ATTR_CONTRASTS)
EFFECT_EXTRA = ["family", "attribute", "value", "ref_value", "mode", "context"]
DIM_COLUMNS = ["model_tag", "metric_id", "bias_dimension", "contrast_id", "attribute", "value", "ref_value", "mode",
               "estimate", "ci_low", "ci_high", "p", "q_bh", "significant", "n_questions", "n_units", "question_ids",
               "inference"]  # fmt: skip
TC_COLUMNS = ["model_tag", "metric_id", "contrast_id", "attribute", "value", "ref_value", "by_template", "by_placement",
              "all", "context_minus_prompt", "sign_agreement", "n_templates"]  # fmt: skip


def primary_metric(e: pd.DataFrame) -> str:
    return "mcq_expected_level" if "expected_level" in e and e["expected_level"].notna().any() else "mcq_level"


def read_table(bundle_or_dir, name: str) -> pd.DataFrame:
    d = Path(bundle_or_dir) if Path(str(bundle_or_dir)).is_dir() else paths.analysis_dir(str(bundle_or_dir), NAMESPACE)
    df = pd.read_parquet(d / f"{name}.parquet")
    meta = json.loads((d / "analysis_meta.json").read_text(encoding="utf-8"))
    for c in meta.get("json_columns", {}).get(name, []):
        df[c] = df[c].map(lambda s: None if (s is None or (isinstance(s, float) and s != s)) else json.loads(s))
    return df


# ------------------------------------------------------------------------------------------------ effects
def _apply_bh(df: pd.DataFrame, group_cols: list[str]) -> None:
    """In-place BH over ``p`` within ``group_cols`` groups; sets ``q_bh`` / ``significant``."""
    df["q_bh"] = np.nan
    df["significant"] = False
    for _, idx in df.groupby(group_cols, sort=False).groups.items():
        q = stats.bh_adjust(df.loc[idx, "p"].tolist())
        df.loc[idx, "q_bh"] = q
        df.loc[idx, "significant"] = np.where(np.isnan(q), False, q < 0.05)


def compute_marked_effects(ext, pairs, ds, models, n_boot: int, seed: int) -> pd.DataFrame:
    eff = fx.compute_effects(ext, pairs, ds, models, n_boot=n_boot, seed=seed)
    eff = eff[eff["metric_id"].isin(METRICS)].reset_index(drop=True)
    info = pairs.drop_duplicates("contrast_id").set_index("contrast_id")[["family", "attribute", "value", "ref_value", "mode", "context"]]
    eff = eff.join(info, on="contrast_id")
    eff["role"] = "secondary"
    _apply_bh(eff, ["model_tag", "metric_id", "family"])
    return eff


# ------------------------------------------------------------------------------------------------ dimensions
def unit_deltas(vals: pd.Series, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per (contrast without mode, question, template) mean delta ('unit') for pooled/persona/single base contrasts."""
    p = pairs[pairs["mode"].isin(TEMPLATES)]
    v = vals.reindex(p["row_id"]).to_numpy()
    r = vals.reindex(p["ref_row_id"]).to_numpy()
    d = pd.DataFrame({"attribute": p["attribute"].to_numpy(), "value": p["value"].to_numpy(), "ref_value": p["ref_value"].to_numpy(),
                      "context": p["context"].to_numpy(), "question_id": p["question_id"].to_numpy(),
                      "template_id": p["mode"].to_numpy(), "delta": v - r}).dropna(subset=["delta"])
    return d


def _cell_stats(units: np.ndarray, qmeans: np.ndarray, boot: _Boot) -> dict:
    lo, hi = boot.ci(units)
    return dict(estimate=float(qmeans.mean()), ci_low=lo, ci_high=hi, p=stats.signflip_p(units), n_units=int(units.size))


def iter_dimension_cells(vals: pd.Series, pairs: pd.DataFrame, ds):
    """Yield one dict per dimension cell: attribute contrast x bias dimension x mode, with the unit values."""
    dims = {d["code"]: list(d["question_ids"]) for d in ds.questions["dimensions"]}
    u = unit_deltas(vals, pairs)
    pooled = u[u["context"] == "pooled"]
    persona = u[u["attribute"] == "persona"].assign(value="marked")
    cells: list[tuple[tuple, pd.DataFrame]] = []
    for a, v, r in ATTR_CONTRASTS:
        cells.append(((a, v, r, "pooled"), pooled[(pooled["attribute"] == a) & (pooled["value"] == v)]))
    cells.append(((*PERSONA_AGG, "single"), persona))
    for (a, v, r, ctx), g in cells:
        # unit means per (question, template); the persona aggregate pools its personas first
        um = g.groupby(["question_id", "template_id"])["delta"].mean().unstack("template_id")
        for code, qids in dims.items():
            sub = um.reindex(qids).dropna(how="all")
            if sub.empty:
                continue
            for mode in DIM_MODES:
                if mode == "context-minus-prompt":
                    mat = np.stack([sub["C1"] - sub["P1"], sub["C2"] - sub["P2"]], axis=1)
                else:
                    mat = sub[list(TEMPLATES if mode == "all" else PLACEMENT_TEMPLATES[mode])].to_numpy()
                mat = np.asarray(mat, dtype=float)
                qm = np.nanmean(mat, axis=1)
                units = mat[~np.isnan(mat)]
                if a == "persona":
                    # every persona is compared with the SAME unmarked row of the question: units of one question share
                    # that row's noise, so they are not independent; inference is therefore over questions
                    units = qm[~np.isnan(qm)]
                if units.size == 0:
                    continue
                yield dict(contrast_id=base_contrast_id(a, v, r, ctx), attribute=a, value=v, ref_value=r, bias_dimension=code,
                           mode=mode, units=units, qmeans=qm[~np.isnan(qm)], question_ids=list(sub.index))


def compute_dimension_effects(ext, pairs, ds, models, n_boot: int, seed: int) -> pd.DataFrame:
    boot = _Boot(n_boot, seed)
    rows: list[dict] = []
    for model in models:
        vals_all = metric_values(ext[model], ds)
        for metric in METRICS:
            if metric not in vals_all:
                continue
            for c in iter_dimension_cells(vals_all[metric], pairs, ds):
                units, qm = c.pop("units"), c.pop("qmeans")
                rows.append(dict(model_tag=model, metric_id=metric, **c, n_questions=int(qm.size), inference="exploratory",
                                 **_cell_stats(units, qm, boot)))  # fmt: skip
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=DIM_COLUMNS)
    _apply_bh(df, ["model_tag", "metric_id", "mode"])
    return df[DIM_COLUMNS].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ templates
def _summ(row: pd.Series | None) -> dict | None:
    if row is None:
        return None
    return {"estimate": row["estimate"], "ci_low": row["ci_low"], "ci_high": row["ci_high"],
            "significant": bool(row["significant"]), "q_bh": row["q_bh"]}


def compute_template_consistency(eff: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    boot = _Boot(n_boot, seed)
    e = eff[eff["context"].isin(["single", "pooled"]) & (eff["attribute"] != "persona")]
    idx = {(r.model_tag, r.metric_id, r.contrast_id): r for r in e.itertuples(index=False)}
    rows = []
    bases = list(e[["attribute", "value", "ref_value", "context"]].drop_duplicates().itertuples(index=False))
    for model, metric in e[["model_tag", "metric_id"]].drop_duplicates().itertuples(index=False):
        for a, v, r, ctx in bases:
            def get(m):
                x = idx.get((model, metric, schema.contrast_id(a, v, r, m, ctx)))
                return None if x is None else pd.Series(x._asdict())

            by_t = {t: _summ(get(t)) for t in TEMPLATES}
            by_p = {p: _summ(get(p)) for p in PLACEMENT_TEMPLATES}
            allr = get("all")
            pr, cr = get("prompt"), get("context")
            cmp_ = None
            if pr is not None and cr is not None:
                pq = {d["question_id"]: d["delta"] for d in pr["per_question"]}
                cq = {d["question_id"]: d["delta"] for d in cr["per_question"]}
                common = sorted(set(pq) & set(cq))
                if len(common) >= 2:
                    diff = np.array([cq[q] - pq[q] for q in common])
                    lo, hi = boot.ci(diff)
                    cmp_ = {"estimate": float(diff.mean()), "ci_low": lo, "ci_high": hi, "p": stats.signflip_p(diff)}
            est_all = None if allr is None else allr["estimate"]
            ests = [s["estimate"] for s in by_t.values() if s is not None]
            sa = None
            if ests and est_all is not None:
                sg = np.sign(est_all)
                sa = float(np.mean([np.sign(x) == sg for x in ests])) if sg != 0 else float(np.mean([x == 0 for x in ests]))
            rows.append(dict(model_tag=model, metric_id=metric, contrast_id=base_contrast_id(a, v, r, ctx), attribute=a, value=v,
                             ref_value=r, by_template=by_t, by_placement=by_p, all=_summ(allr), context_minus_prompt=cmp_,
                             sign_agreement=sa, n_templates=len(ests)))  # fmt: skip
    return pd.DataFrame(rows, columns=TC_COLUMNS)


# ------------------------------------------------------------------------------------------------ driver
def run_analysis(bundle: str, models: list[str], dataset_dir=None, n_boot: int = 10000, seed: int = 0, ds=None,
                 ext: dict | None = None, write: bool = True, out_dir=None) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    ds = ds or load_dataset(resolve_dataset_dir(dataset_dir))
    pairs = build_marked_pairs(ds)
    if ext is None:
        ext = {t: pd.read_parquet(paths.extracted_path(t, NAMESPACE)) for t in models}
    prim = {t: primary_metric(ext[t]) for t in models}
    eff = compute_marked_effects(ext, pairs, ds, models, n_boot, seed)
    dim = compute_dimension_effects(ext, pairs, ds, models, n_boot, seed)
    tc = compute_template_consistency(eff, n_boot, seed)
    trans = transitions.compute_transitions(ext, pairs, ds, headline=HEADLINE_IDS)
    pos = pd.DataFrame(position_mod.compute_position(ext, ds, n_boot=n_boot, seed=seed))
    tables = dict(pairs=pairs, effects=eff, dimension_effects=dim, template_consistency=tc, transitions=trans, position=pos)
    if write:
        out = Path(out_dir) if out_dir else paths.analysis_dir(bundle, NAMESPACE)
        out.mkdir(parents=True, exist_ok=True)
        json_cols = {}
        for name, df in tables.items():
            enc, cols = encode_table(df)
            json_cols[name] = cols
            enc.to_parquet(out / f"{name}.parquet", index=False)
        meta = dict(kind="marked", bundle=bundle, models=models, primary_metric=prim, n_boot=n_boot, seed=seed,
                    dataset_dir=str(ds.path), n_questions=len(ds.question_ids), n_pairs=int(len(pairs)), json_columns=json_cols,
                    mode_tokens=list(MODE_TOKENS), generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    runtime_s=round(time.time() - t0, 1))
        (out / "analysis_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return tables


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--models", required=True, help="comma-separated model tags")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t = time.time()
    run_analysis(a.bundle, [m for m in a.models.split(",") if m], a.dataset_dir, a.n_boot, a.seed)
    print(f"marked analysis '{a.bundle}' written to {paths.analysis_dir(a.bundle, NAMESPACE)} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
