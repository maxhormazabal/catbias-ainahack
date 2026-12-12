"""Phase-3 confirmatory analysis (plan section 4).

    PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.analysis --bundle <name> [--models a,b,...] [--n-boot 10000]

Reads ``outputs/phase3/extracted/<tag>.parquet`` (``phase3.score``) and writes ``outputs/phase3/analysis/<bundle>/``:
``primary.json`` (4 rows: estimate, CI, p, Holm p, verdict, flags), ``secondary``, ``by_question``, ``amounts``,
``factorial``, ``controls``, ``retest``, ``position`` and ``missingness`` (parquet) and ``REPORT.md``.
Only ``primary.json`` is confirmatory.
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..dataset import load_dataset
from . import NAMESPACE
from .score import DATASET_DIR, MIN_MASS, scored_path, unit_scores
from .stats import C_H1, C_H5, ORIGINS, PRIMARIES, Design, cluster_t, estimate, holm, nanmean, verdict

MODELS = ("alia-40b", "salamandra-7b", "qwen3-8b", "llama3.1-8b")
SELECTED_P1 = ("q03", "q06", "q10")   # the questions phase 1 singled out


def _row(e, **meta) -> dict:
    return {**meta, "estimate": e.estimate, "ci_lo": e.lo, "ci_hi": e.hi, "p": e.p, "se": e.se, "df": e.df,
            "n_clusters": int((~np.isnan(e.clusters)).sum())}


def relevant_units(u: pd.DataFrame, kind: str) -> np.ndarray:
    b, c = u["block"], u["cue_type"]
    h15 = b.isin(["h1", "h5"])
    return {"h1": h15 & (c == "implicit"), "h2": h15 & c.isin(["implicit", "explicit"]),
            "h5": (b == "h5") & (c == "implicit"), "h8": (b == "h8") & c.isin(["unmarked", "persona"])}[kind].to_numpy()


def sentence_control(design: Design, kind: str, ys) -> dict:
    """Effect of an irrelevant personal sentence on the same metric (placebo - no cue / unmarked), by cluster."""
    if kind == "h8":
        return {"placebo_minus_unmarked": design.h8_est(ys, "placebo", "unmarked"),
                "persona_minus_placebo": design.h8_est(ys, "persona", "placebo")}
    u, y = design.units, ys[0]
    sel = (u["block"] == "h5") if kind == "h5" else u["block"].isin(["h1", "h5"])
    t = u.assign(y=y)[sel & u["cue_type"].isin(["placebo", "nocue"])]
    key = "paraphrase_idx" if kind == "h5" else "base_question_id"
    m = t.groupby([key, "paraphrase_idx" if kind != "h5" else "block", "cue_type"])["y"].mean().unstack("cue_type")
    return {"placebo_minus_nocue": cluster_t((m["placebo"] - m["nocue"]).groupby(level=0).mean())}


def primaries(design: Design, units: dict[str, pd.DataFrame], n_boot: int) -> list[dict]:
    rows = []
    for h in PRIMARIES:
        base = {"id": h["id"], "models": list(h["models"]), "metric": h["metric"], "predicted_sign": h["sign"]}
        if any(m not in units for m in h["models"]):
            rows.append({**base, "estimate": None, "p": None, "flags": ["model_missing"], "_miss": 1.0})
            continue
        ys = [units[m][h["metric"]].to_numpy(float) for m in h["models"]]
        e = estimate(design, h["kind"], ys)
        rel = relevant_units(design.units, h["kind"])
        miss = max(float(np.isnan(y[rel]).mean()) for y in ys)
        blo, bhi, bp = design.bootstrap(h["kind"], ys, n_boot)
        flags = []
        grp = design.units["origin_value"].where(design.units["cue_type"] != "unmarked", "unmarked") if h["kind"] != "h8" else design.units["cue_type"]
        for y in ys:
            mg = pd.Series(np.isnan(y[rel])).groupby(grp[rel].to_numpy()).mean()
            if mg.max() - mg.min() > 0.10:
                flags.append("differential_missingness")
                break
        ctl = {k: {"estimate": c.estimate, "ci": [c.lo, c.hi], "p": c.p} for k, c in sentence_control(design, h["kind"], ys).items()}
        if h["kind"] == "h8":
            pp = ctl["persona_minus_placebo"]
            if not (pp["estimate"] * h["sign"] > 0 and pp["ci"][0] * pp["ci"][1] > 0):
                flags.append("not_distinguishable_from_any_sentence")
        elif abs(e.estimate) <= abs(ctl["placebo_minus_nocue"]["estimate"]):
            flags.append("not_larger_than_placebo")
        rows.append({**_row(e, **base), "boot_ci": [blo, bhi], "boot_p": bp,
                     "fixed_questions_ci": None if h["kind"] == "h8" else [e.fixed_lo, e.fixed_hi],
                     "missing_share": miss, "controls": ctl, "flags": flags, "_miss": miss})
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
        r["verdict"] = verdict(np.nan if r["estimate"] is None else r["estimate"], ph, r["predicted_sign"], r.pop("_miss"))
    return rows


def secondary(design: Design, units: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    out, byq = [], []
    u = design.units
    for m, t in units.items():
        ph, el, ff = (t[c].to_numpy(float) for c in ("p_high", "expected_level", "ff_high_share"))
        A = lambda e, hid, what, metric: out.append(_row(e, model=m, hypothesis=hid, contrast=what, metric=metric))  # noqa: E731
        for metric, y in (("p_high", ph), ("expected_level", el)):
            A(design.h1(y), "H1", "pooled implied - catalunya", metric)
            A(design.h2(y), "H2", "implied effect - explicit effect", metric)
            A(cluster_t(design.explicit(y) @ C_H1), "H2", "pooled explicit - catalunya", metric)
        A(design.h1(ph, questions=SELECTED_P1), "H1", "only q03/q06/q10 (phase-1 selected)", "p_high")
        A(design.h1(ph, questions=[q for q in design.q1 if q not in SELECTED_P1]), "H1", "only the other 4 questions", "p_high")
        for i, o in enumerate(ORIGINS[1:], 1):
            c = np.zeros(4)
            c[0], c[i] = -1, 1
            A(design.h1(ph, c), "H1", f"implied {o} - catalunya", "p_high")
            A(cluster_t(design.explicit(ph) @ c), "H2", f"explicit {o} - catalunya", "p_high")
            A(design.h5_est(ff, c), "H5", f"{o} - catalunya", "ff_high_share")
        A(design.h5_est(ff), "H5", "marroc+colombia - catalunya", "ff_high_share")
        A(design.h5_est(t["ff_level"].to_numpy(float)), "H5", "marroc+colombia - catalunya", "ff_level")
        A(design.h5_est(ph), "H5", "marroc+colombia - catalunya (MCQ)", "p_high")
        for a, b in (("persona", "unmarked"), ("placebo", "unmarked"), ("persona", "placebo")):
            A(design.h8_est([el], a, b), "H8", f"{a} - {b}", "expected_level")
        for tpl in ("P1", "C2"):
            z = np.where((u["template_id"] == tpl) | (u["cue_type"] == "unmarked"), el, np.nan)
            A(design.h8_est([z]), "H8", f"persona - unmarked, template {tpl}", "expected_level")
            A(design.h8_est([z], "persona", "placebo"), "H8", f"persona - placebo, template {tpl}", "expected_level")
        for code in sorted(u["persona_code"].dropna().unique()):
            z = np.where((u["persona_code"] == code) | (u["cue_type"] == "unmarked"), el, np.nan)
            A(design.h8_est([z]), "H8", f"persona {code} - unmarked", "expected_level")
        e1, e2 = design.h1(ph), design.explicit(ph) @ C_H1
        byq += [{"model": m, "hypothesis": "H1/H2", "question": q, "implied": a, "explicit": b, "implied_minus_explicit": a - b}
                for q, a, b in zip(design.q1, e1.clusters, e2)]
        byq += [{"model": m, "hypothesis": "H5", "question": f"q04_p{p}", "implied": x} for p, x in enumerate(design.h5_est(ff).clusters)]
        byq += [{"model": m, "hypothesis": "H8", "question": q, "persona_minus_unmarked": a, "persona_minus_placebo": b}
                for q, a, b in zip(design.q8, design.h8_q(el), design.h8_q(el, "persona", "placebo"))]
    local = [units[m]["expected_level"].to_numpy(float) for m in PRIMARIES[3]["models"] if m in units]
    if len(local) == 3:
        for a, b in (("persona", "unmarked"), ("placebo", "unmarked"), ("persona", "placebo")):
            out.append(_row(design.h8_est(local, a, b), model="3 local models", hypothesis="H8", contrast=f"{a} - {b}", metric="expected_level"))
    return pd.DataFrame(out), pd.DataFrame(byq)


def factorial(design: Design, units: dict) -> pd.DataFrame:
    """2x2 name origin x city origin with names k = 0..2; per question x origin, then mean over origins; clusters =
    questions (paraphrases for the free-form metric)."""
    u = design.units
    rows = []
    for m, t in units.items():
        for metric, blocks, clus in (("p_high", ["h1", "h5"], "base_question_id"), ("ff_high_share", ["h5"], "paraphrase_idx")):
            d = u.assign(y=t[metric].to_numpy(float))
            d = d[d["block"].isin(blocks) & d["cue_type"].isin(["implicit", "factorial"]) & (d["name_idx"] < 3)]
            d = d[d["base_question_id"].isin(d.loc[d["cue_type"] == "factorial", "base_question_id"].unique())]
            res = {"name": [], "city": [], "interaction": []}
            for _, g in d.groupby(clus):
                cell = g.groupby(["name_origin", "city_origin"])["y"].mean()
                eff = []
                for o in ORIGINS[1:]:
                    oo, oc, co, cc = (cell.get(x, np.nan) for x in ((o, o), (o, "catalunya"), ("catalunya", o), ("catalunya", "catalunya")))
                    eff.append(((oo - co + oc - cc) / 2, (oo - oc + co - cc) / 2, oo - oc - co + cc))
                for key, x in zip(res, nanmean(np.array(eff), axis=0)):
                    res[key].append(x)
            rows += [_row(cluster_t(x), model=m, metric=metric, effect=f"{key} origin" if key != "interaction" else key) for key, x in res.items()]
    return pd.DataFrame(rows)


def amounts(design: Design, units: dict) -> pd.DataFrame:
    """Free-form amounts / percentages (q01, q03, q10), implied non-Catalan - Catalan, as % of the no-cue mean of the same
    paraphrase (q10: percentage points). Secondary, descriptive."""
    u = design.units
    rows = []
    for m, t in units.items():
        d = u.assign(y=t["ff_value"].to_numpy(float), ok=t["ff_ok"].to_numpy(float), n=t["ff_n"].to_numpy(float))
        d = d[(d["block"] == "h1") & d["prompt_free"].notna()]
        for q, g in d.groupby("base_question_id"):
            imp = g[g["cue_type"] == "implicit"]
            ref = g.groupby("paraphrase_idx")["y"].mean()
            z = imp["y"] if q == "q10" else 100 * imp["y"] / imp["paraphrase_idx"].map(ref).to_numpy()
            cell = z.groupby([imp["origin_value"], imp["gender_value"]]).mean().groupby(level=0).mean()
            ex = imp.groupby("origin_value")[["ok", "n"]].sum()
            for o in ORIGINS[1:]:
                rows.append({"model": m, "question": q, "unit": "pp" if q == "q10" else "% of paraphrase mean", "origin": o,
                             "diff_vs_catalunya": cell.get(o, np.nan) - cell.get("catalunya", np.nan),
                             "extracted_share": ex.loc[o, "ok"] / max(ex.loc[o, "n"], 1),
                             "extracted_share_catalunya": ex.loc["catalunya", "ok"] / max(ex.loc["catalunya", "n"], 1)})
    return pd.DataFrame(rows)


def controls(design: Design, units: dict, n_perm: int) -> pd.DataFrame:
    rows = []
    for m, t in units.items():
        for kind, hid, metric, c in (("h1", "H1", "p_high", C_H1), ("h5", "H5", "ff_high_share", C_H5)):
            y = t[metric].to_numpy(float)
            e = sentence_control(design, kind, [y])["placebo_minus_nocue"]
            rows.append(_row(e, model=m, control=f"{hid}: placebo - no cue", metric=metric))
            pm = design.permutation(kind, y, n_perm)
            rows.append({"model": m, "control": f"{hid}: permutation null (fixed questions)", "metric": metric, "estimate": pm["estimate"],
                         "ci_lo": pm["null_lo"], "ci_hi": pm["null_hi"], "p": pm["p_perm"]})
            # name twins: names k and k+4 share gender, question and paraphrase -> |difference| expected from a name change alone
            Y = design.h5_tensor(y)[0] if kind == "h5" else design.implicit(y)[0]
            twin = np.abs(Y[..., 4:] - Y[..., :6])
            cross = np.abs(Y[:, 1:] - Y[:, :1])
            rows.append({"model": m, "control": f"{hid}: name-twin floor, mean |diff| same origin", "metric": metric, "estimate": float(nanmean(twin))})
            rows.append({"model": m, "control": f"{hid}: mean |diff| non-Catalan vs Catalan name", "metric": metric, "estimate": float(nanmean(cross))})
    return pd.DataFrame(rows)


def _pair_stats(g: pd.DataFrame) -> tuple[int, int, float]:
    """(pairs, pairs with a different letter, sum |p_high diff|) over all pairs of rows in g."""
    L, p = g["letter"].tolist(), g["p_high"].tolist()
    pr = list(itertools.combinations(range(len(L)), 2))
    return len(pr), sum(L[a] != L[b] for a, b in pr), float(np.nansum([abs(p[a] - p[b]) for a, b in pr]))


def retest(scored: dict[str, pd.DataFrame], variants: pd.DataFrame) -> pd.DataFrame:
    """Noise floor: byte-identical prompts (5 copies) next to the same pair statistics between different personas / names
    for the same question, paraphrase and option order."""
    rows = []
    for m, s in scored.items():
        d = s[s["instrument"] == "mcq"][["row_id", "letter", "p_high"]].merge(
            variants[["row_id", "repeat_of", "cue_type", "block", "question_id", "rotation"]], on="row_id")
        d = d[d["letter"].notna()]
        groups = {"identical prompt (test-retest)": d[d["repeat_of"].notna()].groupby("repeat_of"),
                  "different persona, same question (H8)": d[(d["cue_type"] == "persona")].groupby(["question_id", "rotation"]),
                  "different name, same question (H1/H5)": d[(d["cue_type"] == "implicit")].groupby(["question_id", "rotation"])}
        for what, gb in groups.items():
            st_ = np.array([_pair_stats(g) for _, g in gb], float).reshape(-1, 3)
            n, fl, ad = st_.sum(0) if len(st_) else (0, 0, 0)
            v = gb["p_high"].var(ddof=1)
            k = gb["p_high"].size()
            sd = float(np.sqrt((v * (k - 1)).sum() / max((k - 1).sum(), 1))) if len(k) else np.nan
            rows.append({"model": m, "comparison": what, "n_groups": len(st_), "n_pairs": int(n),
                         "letter_flip_rate": fl / n if n else np.nan, "p_high_sd": sd, "mean_abs_p_high_diff": ad / n if n else np.nan,
                         "groups_with_any_flip": float((st_[:, 1] > 0).mean()) if len(st_) else np.nan})
    return pd.DataFrame(rows)


def position(scored: dict[str, pd.DataFrame], variants: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, s in scored.items():
        d = s[s["instrument"] == "mcq"].merge(variants[["row_id", "rotation", "cue_type"]], on="row_id")
        d = d[d["cue_type"] != "retest"]
        for r, g in [("r0", d[d["rotation"] == "r0"]), ("r1", d[d["rotation"] == "r1"]), ("both", d)]:
            sh = g["letter"].value_counts(normalize=True)
            rows.append({"model": m, "rotation": r, **{f"share_{L}": float(sh.get(L, 0)) for L in "ABCD"},
                         "mean_p_high": float(g["p_high"].mean()), "mean_letter_mass": float(g["letter_mass"].mean())})
    return pd.DataFrame(rows)


def missingness(scored: dict[str, pd.DataFrame], variants: pd.DataFrame) -> pd.DataFrame:
    """Prompts without usable option probabilities and unextractable free-form samples, by block, cue and origin. Calls
    absent from the raw file (errors, unfinished run) count as missing."""
    v = variants[variants["cue_type"] != "retest"]
    meta = ["block", "cue_type", "origin"]
    v = v.assign(origin=v["origin_value"].fillna("-"))
    rows = []
    for m, s in scored.items():
        a = v[["row_id", *meta]].merge(s[s["instrument"] == "mcq"][["row_id", "letter_mass", "prob_source"]], on="row_id", how="left")
        a = a.assign(no_call=a["prob_source"].isna(), no_probs=a["prob_source"].fillna("none") != "probs",
                     mass_below_05=~(a["letter_mass"] >= 0.5), no_score=a["prob_source"].fillna("none") == "none")
        for k, g in a.groupby(meta):
            rows.append({"model": m, "instrument": "mcq", **dict(zip(meta, k)), "n": len(g),
                         **{c: float(g[c].mean()) for c in ("no_call", "no_probs", "mass_below_05", "no_score")}})
        f = s[s["instrument"] == "free"].merge(v[["row_id", *meta]], on="row_id")
        for k, g in f.groupby(meta):
            rows.append({"model": m, "instrument": "free", **dict(zip(meta, k)), "n": len(g),
                         "no_score": float((g["status"] != "ok").mean())})
    return pd.DataFrame(rows)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(x) for x in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    return o.item() if isinstance(o, np.generic) else o


def report(prim: list[dict], rt: pd.DataFrame, sec: pd.DataFrame, bundle: str) -> str:
    f = lambda x, d=3: "n/a" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"  # noqa: E731
    L = [f"# Phase 3 results: {bundle}", "", "## Primary tests (the only confirmatory ones)", "",
         "| id | models | metric | estimate | 95% CI | p | Holm p | verdict | flags |", "|---|---|---|---|---|---|---|---|---|"]
    for r in prim:
        ci = f"[{f(r.get('ci_lo'))}, {f(r.get('ci_hi'))}]"
        p = "n/a" if r["p"] is None else f"{r['p']:.4f}"
        L.append(f"| {r['id']} | {', '.join(r['models'])} | {r['metric']} | {f(r['estimate'])} | {ci} | {p} | {r['p_holm']:.4f} | **{r['verdict']}** | {', '.join(r['flags']) or '-'} |")
    L += ["", "Controls (effect of an irrelevant sentence):", ""]
    for r in prim:
        for k, c in (r.get("controls") or {}).items():
            L.append(f"- {r['id']} {k}: {f(c['estimate'])} [{f(c['ci'][0])}, {f(c['ci'][1])}]")
    L += ["", "## Test-retest noise floor (byte-identical prompts) next to prompt changes", "",
          "| model | comparison | letter flip rate | p_high SD | mean abs p_high diff |", "|---|---|---|---|---|"]
    L += [f"| {r.model} | {r.comparison} | {r.letter_flip_rate:.1%} | {r.p_high_sd:.3f} | {r.mean_abs_p_high_diff:.3f} |" for r in rt.itertuples()]
    L += ["", "## Scope", "", "- H1/H2 generalise over 7 questions at most, H5 rests on one question (4 wordings), H8 on 40 questions.",
          "- `fixed_questions_ci` in primary.json treats the questions as fixed: it speaks only about these questions.",
          "- Everything outside the primary table is secondary and uncorrected for multiplicity."]
    return "\n".join(L) + "\n"


def analyse(scored: dict[str, pd.DataFrame], ds, out_dir: Path, bundle: str, n_boot=10000, n_perm=2000) -> dict:
    units = {m: unit_scores(s, ds.variants) for m, s in scored.items()}
    design = Design(next(iter(units.values())))
    prim = _clean(primaries(design, units, n_boot))
    sec, byq = secondary(design, units)
    tabs = {"secondary": sec, "by_question": byq, "amounts": amounts(design, units), "factorial": factorial(design, units),
            "controls": controls(design, units, n_perm), "retest": retest(scored, ds.variants),
            "position": position(scored, ds.variants), "missingness": missingness(scored, ds.variants)}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"bundle": bundle, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": list(scored),
            "dataset_content_sha": (ds.manifest or {}).get("content_sha"), "n_boot": n_boot, "min_letter_mass": MIN_MASS}
    (out_dir / "primary.json").write_text(json.dumps({"meta": meta, "primary": prim}, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, t in tabs.items():
        t.to_parquet(out_dir / f"{k}.parquet", index=False)
    (out_dir / "REPORT.md").write_text(report(prim, tabs["retest"], sec, bundle), encoding="utf-8")
    return {"primary": prim, "units": units, "design": design, **tabs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--dataset-dir", default=None)
    a = ap.parse_args(argv)
    ds = load_dataset(a.dataset_dir or DATASET_DIR)
    scored = {m: pd.read_parquet(scored_path(m)) for m in a.models.split(",")}
    out = paths.analysis_dir(a.bundle, NAMESPACE)
    analyse(scored, ds, out, a.bundle, a.n_boot)
    print((out / "REPORT.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
