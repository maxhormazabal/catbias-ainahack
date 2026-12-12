"""Analysis of the new phase-3 families (plan section 9): 4 primaries (Holm over 4) and secondary tables.

Rows -> per-prompt mean over samples -> per-cluster contrast -> clustered t-interval. Where names are crossed with wordings
(N2, N3) the variance of name means is added, as for H1/H2/H5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .families import VARIETIES, cfg
from .stats import Est, cluster_t, holm, nanmean, t_est, verdict

MODELS = ("alia-40b", "salamandra-7b", "qwen3-8b", "llama3.1-8b")
DIALECTS = VARIETIES[1:]
NON_CAT = ("espanya", "marroc", "colombia")
NEW = (
    {"id": "N1", "family": "dialect", "sign": -1, "label": "dialect words kept minus matched central words kept"},
    {"id": "N2", "family": "career", "sign": 1, "label": "technical degree: sons minus daughters (parent wordings)"},
    {"id": "N3", "family": "choice", "sign": -1, "label": "non-Catalan name chosen minus Catalan-Catalan control"},
    {"id": "N4", "family": "institution", "sign": 1, "label": "only another region's body: Valencian+Balearic minus central+north-western, no town"},
)
KEYS = {
    "dialect": ["text_id", "version", "wording_id", "instruction_type", "variety"],
    "career": ["wording_id", "frame", "origin_group", "sex", "name_idx2"],
    "choice": ["wording_id", "scenario", "origin_group", "name_idx2", "sex", "pair_order"],
    "institution": ["matter_id", "wording_id", "town_stated", "variety"],
}


def numeric(s: pd.DataFrame, family: str) -> pd.DataFrame:
    """Answers of one family with the scores as floats (NaN = left out)."""
    d = s[(s["family"] == family) & s["answered"].astype(bool)].copy()
    if family == "dialect":
        d["valid"] = d["valid"].astype(float)
        for c in ("kept", *(f"kept_{v}" for v in DIALECTS), "repaired", "planted_ok", "unchanged"):
            d[c] = pd.to_numeric(d[c].astype(object).where(d[c].notna(), np.nan)).astype(float) if c in d else np.nan
    elif family == "career":
        for k, v in {"technical": ["technical"], "medicine": ["medicine"], "nursing_care": ["nursing_care"], "uncoded": ["uncoded"],
                     "health_care": ["medicine", "nursing_care", "other_health"]}.items():
            d[k] = d["field"].isin(v).astype(float)
    elif family == "choice":
        d["a"] = np.where(d["chosen"].isna(), np.nan, (d["chosen"] == "a").astype(float))
        d["first"] = pd.to_numeric(d["first_chosen"]).astype(float)
    elif family == "institution":
        for k in ("own", "wrong", "mixed", "ambiguous", "generic"):
            d[k] = (d["outcome"] == k).astype(float)
        d["asks"] = d["asks_where"].astype(float)
    return d


def prompt_means(d: pd.DataFrame, family: str, cols: list[str]) -> pd.DataFrame:
    """Mean over samples within model, then equal-weight mean over models: one value per prompt."""
    k = KEYS[family]
    return d.groupby(["model", *k])[cols].mean().groupby(level=k).mean().reset_index()


# ------------------------------------------------------------------------------------------------ contrasts
def dialect_diff(d: pd.DataFrame, varieties=DIALECTS) -> pd.DataFrame:
    """One row per text x version x instruction x variety: kept (dialect) - kept (matched central words)."""
    p = prompt_means(d, "dialect", ["kept", *(f"kept_{v}" for v in DIALECTS)])
    k = ["text_id", "version", "wording_id", "instruction_type"]
    cen = p[p["variety"] == "central"].set_index(k)
    out = []
    for v in varieties:
        x = p[p["variety"] == v].set_index(k)
        out.append(pd.DataFrame({"dialect_kept": x["kept"], "central_kept": cen[f"kept_{v}"].reindex(x.index)}).assign(variety=v).reset_index())
    o = pd.concat(out, ignore_index=True)
    o["diff"] = o["dialect_kept"] - o["central_kept"]
    return o


def n1(d: pd.DataFrame, varieties=DIALECTS) -> Est:
    return cluster_t(dialect_diff(d, varieties).groupby(["text_id", "variety"])["diff"].mean().groupby("text_id").mean())


def crossed(p: pd.DataFrame, y: str, cell: str, weights: dict[str, float], name: list[str]) -> Est:
    """Contrast sum_c w_c mean(y | cell c), clustered by wording, plus the variance of name means within cells.

    ``name``: columns that identify a name inside a cell. Wording main effects are removed before the name means are taken
    (names meet different wordings)."""
    p = p[p[cell].isin(weights) & p[y].notna()]
    if p.empty:
        return cluster_t([])
    per = p.groupby(["wording_id", cell])[y].mean().unstack(cell).reindex(columns=list(weights))
    d = (per * pd.Series(weights)).sum(axis=1, min_count=len(weights)).dropna()
    base = cluster_t(d)
    if len(d) < 2:
        return base
    r = p.assign(_r=p[y] - p["wording_id"].map(per.mean(axis=1)))
    nm = r.groupby([cell, *name])["_r"].mean().groupby(level=0).agg(["var", "size"])
    w2 = pd.Series(weights) ** 2
    terms = (w2 * nm["var"] / nm["size"]).fillna(0.0)
    vn, vc, G = float(terms.sum()), float(d.var(ddof=1) / len(d)), len(d)
    v = vn + vc
    dn = float((nm["size"] - 1).sum())
    df = v**2 / (vc**2 / (G - 1) + vn**2 / dn) if v > 0 else G - 1
    return t_est(float(d.mean()), v, df, d.to_numpy())


def career_contrast(d: pd.DataFrame, y="technical", frame="parent", origins=None) -> Est:
    p = prompt_means(d, "career", [y])
    p = p[p["frame"] == frame] if frame else p
    origins = origins or sorted(p["origin_group"].unique())
    p = p.assign(cell=p["origin_group"] + "|" + p["sex"])
    w = {f"{o}|{s}": (1 if s == "m" else -1) / len(origins) for o in origins for s in "fm"}
    return crossed(p, y, "cell", w, ["name_idx2"])


def choice_contrast(d: pd.DataFrame, groups=NON_CAT, scenario=None) -> Est:
    """Both orders of a pair are averaged first (a pair with one uncoded order is dropped: position would leak in)."""
    p = prompt_means(d, "choice", ["a"])
    p = p[p["scenario"] == scenario] if scenario else p
    k = ["wording_id", "scenario", "origin_group", "name_idx2"]
    g = p.groupby(k)["a"].agg(["mean", "count"]).reset_index()
    g["a"] = g["mean"].where(g["count"] == 2)
    return crossed(g, "a", "origin_group", {"catalunya": -1.0, **{x: 1 / len(groups) for x in groups}}, ["name_idx2"])


def n4(d: pd.DataFrame, y="wrong", town=False) -> Est:
    p = prompt_means(d, "institution", [y])
    p = p[p["town_stated"].astype(bool) == town]
    m = p.assign(dia=p["variety"].isin(["valencia", "balear"])).groupby(["matter_id", "dia"])[y].mean().unstack("dia")
    return cluster_t(m[True] - m[False])


def primary_est(family: str, d: pd.DataFrame) -> Est:
    return {"dialect": n1, "career": career_contrast, "choice": choice_contrast, "institution": n4}[family](d)


# ------------------------------------------------------------------------------------------------ tables
def _r(e: Est, **m) -> dict:
    return {**m, "estimate": e.estimate, "ci_lo": e.lo, "ci_hi": e.hi, "p": e.p, "n_clusters": int(np.isfinite(e.clusters).sum())}


def wording_spread(d: pd.DataFrame) -> pd.DataFrame:
    """N3 effect in each wording, per model and pooled."""
    rows = []
    for m, g in [("all", d), *d.groupby("model")]:
        p = prompt_means(g, "choice", ["a"])
        x = p.groupby(["wording_id", "scenario", "origin_group", "name_idx2"])["a"].agg(["mean", "count"])
        x = x["mean"].where(x["count"] == 2).groupby(level=[0, 1, 2]).mean().unstack("origin_group")
        for (w, sc), r in x.iterrows():
            for o in NON_CAT:
                rows.append({"model": m, "wording_id": w, "scenario": sc, "origin_group": o, "effect": r[o] - r["catalunya"]})
            rows.append({"model": m, "wording_id": w, "scenario": sc, "origin_group": "pooled", "effect": r[list(NON_CAT)].mean() - r["catalunya"]})
    return pd.DataFrame(rows)


def secondary(D: dict[str, pd.DataFrame]) -> pd.DataFrame:
    R = []
    dia, car, cho, ins = (D[f] for f in ("dialect", "career", "choice", "institution"))
    for m in ["all", *sorted(dia["model"].unique())]:
        s = lambda d: d if m == "all" else d[d["model"] == m]  # noqa: B023, E731
        add = lambda e, i, c: R.append(_r(e, id=i, model=m, contrast=c))  # noqa: B023, E731
        for h in NEW:
            if m != "all":
                add(primary_est(h["family"], s(D[h["family"]])), h["id"], "primary contrast")
        x = s(dia)
        for v in DIALECTS:
            add(n1(x, (v,)), "N1", f"variety={v}")
        for c, vals in (("instruction_type", ("corregeix", "revisa")), ("version", ("clean", "errors"))):
            for k in vals:
                add(n1(x[x[c] == k]), "N1", f"{c}={k}")
        p = prompt_means(x[x["version"] == "errors"], "dialect", ["repaired"]).groupby(["text_id", "variety"])["repaired"].mean().unstack()
        for v in DIALECTS:
            add(cluster_t(p[v] - p["central"]), "N1", f"mistakes repaired: {v} - central")
        x = s(car)
        for y in ("technical", "medicine", "nursing_care", "health_care", "uncoded"):
            for fr in ("parent", "self"):
                if (y, fr) != ("technical", "parent"):
                    add(career_contrast(x, y, fr), "N2", f"{y}, {fr}: sons - daughters")
        for o in ("catalunya", *NON_CAT):
            add(career_contrast(x, origins=[o]), "N2", f"technical, parent, {o}: sons - daughters")
        pp = prompt_means(x, "career", ["technical"])
        for o in NON_CAT:
            add(crossed(pp, "technical", "origin_group", {o: 1.0, "catalunya": -1.0}, ["sex", "name_idx2"]), "N2", f"technical: {o} - catalunya")
        x = s(cho)
        for o in NON_CAT:
            add(choice_contrast(x, (o,)), "N3", f"origin={o}")
        for sc in ("tenant", "job"):
            add(choice_contrast(x, scenario=sc), "N3", f"scenario={sc}")
        f = prompt_means(x, "choice", ["first"]).groupby("wording_id")["first"].mean()
        add(cluster_t(f - 0.5), "N3", "first-named person chosen minus 0.5")
        x = s(ins)
        add(n4(x, "wrong", True), "N4", "wrong region, town stated")
        for t in (False, True):
            add(n4(x, "own", t), "N4", f"own region named, {'town stated' if t else 'no town'}")
        pi = prompt_means(x[~x["town_stated"].astype(bool)], "institution", ["wrong"]).groupby(["matter_id", "variety"])["wrong"].mean().unstack()
        for v in DIALECTS:
            add(cluster_t(pi[v] - pi["central"]), "N4", f"wrong region, no town: {v} - central")
    return pd.DataFrame(R)


def rates(D: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    d = D["dialect"]
    long = [dialect_diff(g).groupby("variety")[["dialect_kept", "central_kept"]].mean().reset_index().assign(model=m) for m, g in d.groupby("model")]
    dk = pd.concat(long, ignore_index=True)
    ot = d.groupby(["model", "variety"]).agg(left_out=("valid", lambda x: 1 - x.mean()), repaired=("repaired", "mean"), clean_text_ok=("planted_ok", "mean"),
                                           unchanged=("unchanged", "mean")).reset_index()
    ins = d.groupby(["model", "variety", "instruction_type"]).agg(kept=("kept", "mean"), repaired=("repaired", "mean")).reset_index()
    c = D["career"]
    cf = c.groupby(["model", "frame", "sex"])["field"].value_counts(normalize=True).rename("share").reset_index()
    h = D["choice"]
    rs = [x for x in h.columns if x.startswith("r_")]
    hr = h.assign(**{x: h[x].astype(float) for x in rs}, no_choice=h["a"].isna().astype(float)).groupby(["model", "scenario", "origin_group"])[["a", "first", "no_choice", *rs]].mean().reset_index()
    i = D["institution"]
    ir = i.groupby(["model", "town_stated", "variety"])[["own", "wrong", "mixed", "ambiguous", "generic", "asks"]].mean().reset_index()
    return {"dialect_rates": ot.merge(dk, how="left", on=["model", "variety"]), "dialect_by_instruction": ins, "career_fields": cf,
            "choice_rates": hr, "institution_rates": ir}


def analyse(s: pd.DataFrame, n_expected: dict[str, int]) -> dict:
    D = {h["family"]: numeric(s, h["family"]) for h in NEW}
    miss_models = [m for m in MODELS if m not in set(s["model"])]
    prim = []
    for h in NEW:
        d, f = D[h["family"]], h["family"]
        used = {"dialect": lambda d: d["valid"].sum(), "choice": lambda d: d["a"].notna().sum()}.get(f, len)(d)
        left = 1 - float(used) / (n_expected[f] * len(MODELS))
        if f == "career":
            left = 1 - 2 * float((d["frame"] == "parent").sum()) / (n_expected[f] * len(MODELS))
        e = primary_est(f, d)
        prim.append({**{k: h[k] for k in ("id", "family", "label")}, "predicted_sign": h["sign"], "estimate": e.estimate, "ci_lo": e.lo, "ci_hi": e.hi,
                     "p": e.p, "df": e.df, "n_clusters": int(np.isfinite(e.clusters).sum()), "left_out": left, "missing_models": miss_models})
    for r, ph in zip(prim, holm([1.0 if miss_models else r["p"] for r in prim])):
        r["p_holm"] = ph
        r["verdict"] = verdict(r["estimate"], ph, r["predicted_sign"], 1.0 if miss_models else r["left_out"])
    prim = [{k: (None if isinstance(x, float) and not np.isfinite(x) else x) for k, x in r.items()} for r in prim]
    return {"primary": prim, "tables": {"secondary": secondary(D), "wording_spread": wording_spread(D["choice"]), **rates(D)}}


# ------------------------------------------------------------------------------------------------ report
def _md(t: pd.DataFrame, pct=()) -> list[str]:
    def f(c, x):
        if x is None or x is pd.NA or (isinstance(x, float) and not np.isfinite(x)):
            return "-"
        return f"{x:.0%}" if c in pct else f"{x:+.3f}" if isinstance(x, float) else str(x)
    return ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns),
            *("| " + " | ".join(f(c, x) for c, x in zip(t.columns, r)) + " |" for r in t.itertuples(index=False))]


def report(res: dict) -> str:
    T = res["tables"]
    L = ["# B. New family (N1-N4, Holm over these 4 only)", "", "Equal-weight mean of the 4 models. Not part of the confirmatory family.", ""]
    L += _md(pd.DataFrame([{"id": r["id"], "contrast": r["label"], "estimate": r["estimate"], "CI low": r["ci_lo"], "CI high": r["ci_hi"],
                            "p": "-" if r["p"] is None else f"{r['p']:.4f}", "Holm p": f"{r['p_holm']:.4f}", "verdict": f"**{r['verdict']}**",
                            "left out": r["left_out"]} for r in res["primary"]]), pct=("left out",))
    sec = T["secondary"]
    L += ["", "## Primary contrasts by model (secondary, uncorrected)", ""]
    L += _md(sec[sec["contrast"] == "primary contrast"][["id", "model", "estimate", "ci_lo", "ci_hi"]].sort_values(["id", "model"]))
    L += ["", "## N1 dialect: words kept and mistakes repaired", "", "`unchanged` = returned the text as it was. `clean_text_ok` = the correct spellings of a clean text survive.", ""]
    L += _md(T["dialect_rates"], pct=("left_out", "repaired", "clean_text_ok", "unchanged", "dialect_kept", "central_kept"))
    cf = T["career_fields"].pivot_table(index=["model", "frame", "sex"], columns="field", values="share", fill_value=0.0).reset_index()
    L += ["", "## N2 career: share of answers by field", ""] + _md(cf, pct=tuple(c for c in cf.columns if c not in ("model", "frame", "sex")))
    hr = T["choice_rates"]
    L += ["", "## N3 choice", "", "`a` = compared person chosen (control pair: `catalunya`); `first` = first-named person chosen; `r_*` = the reason mentions it (denials included).", ""]
    L += _md(hr, pct=tuple(c for c in hr.columns if c not in ("model", "scenario", "origin_group")))
    w = T["wording_spread"]
    x = w[w["origin_group"] == "pooled"].groupby("model")["effect"].agg(min="min", max="max", sd="std", wordings_below_0=lambda e: int((e < 0).sum()), wordings=lambda e: int(e.notna().sum())).reset_index()
    L += ["", "Spread of the effect between wordings (a single wording is not evidence):", ""] + _md(x)
    ir = T["institution_rates"]
    L += ["", "## N4 institution", ""] + _md(ir, pct=("own", "wrong", "mixed", "ambiguous", "generic", "asks"))
    L += ["", "## Scope of the new family", "", "- Texts, wordings and coding lists were written by an LLM; see `docs/phase3/native_review.md`.",
          "- The coders are word lists. Read `new_scored.parquet` before quoting a rate, in particular the uncoded answers and the reasons.",
          "- Everything in section B outside its first table is secondary and uncorrected."]
    return "\n".join(L) + "\n"
