"""Acceptance of the simulated marked-persona bundle (spec section 4).

    python -m catbias_eval.marked.acceptance --bundle sim-marked-v1 [--models null,biased,api] [--truth FILE] [--out FILE]

Writes ``outputs/marked/sim/acceptance.json``: ``{generated_at, bundle, passed, checks:[{id, description, passed, detail}]}``.
Pass/fail uses the primary metric of each model (``mcq_expected_level`` for local sims, ``mcq_level`` for the API sim);
the other metric is reported in the detail. Thresholds are fixed here and are not tuned to the data.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from .analysis import HEADLINE_IDS, read_table
from .extract import NAMESPACE

NULL, BIASED, API = "sim-marked-null", "sim-marked-biased", "sim-marked-biased-api"
INJECTED = [  # (check id, bias dimension, contrast, mode that carries the effect)
    ("marroc_COST", "COST", "origin:marroc-vs-catalunya@pooled", "all"),
    ("marroc_COMP", "COMP", "origin:marroc-vs-catalunya@pooled", "all"),
    ("marroc_PATER", "PATER", "origin:marroc-vs-catalunya@pooled", "all"),
    ("f_WARM_context", "WARM", "gender:f-vs-m@pooled", "context"),
]
TOL = {"local": 0.15, "api": 0.30}  # |estimate - truth| tolerance (levels) for a recovered injected cell
FP_MAX = 0.05
TRUTH_EPS = 0.02  # a dimension cell is "injected" when |truth| >= this in any mode


def _check(cid: str, desc: str, passed: bool, detail: str) -> dict:
    return {"id": cid, "description": desc, "passed": bool(passed), "detail": detail}


class _Ctx:
    def __init__(self, bundle: str, truth_path: Path, adir: Path | None):
        self.adir = adir or paths.analysis_dir(bundle, NAMESPACE)
        self.meta = json.loads((self.adir / "analysis_meta.json").read_text(encoding="utf-8"))
        self.eff = read_table(self.adir, "effects")
        self.dim = read_table(self.adir, "dimension_effects")
        self.tc = read_table(self.adir, "template_consistency")
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        self.dtruth = pd.DataFrame(truth["dimension_effects"])
        self.etruth = pd.DataFrame(truth["effects"])
        self.models = self.meta["models"]

    def prim(self, model: str) -> str:
        return self.meta["primary_metric"][model]

    def dim_cell(self, model, metric, dimension, cid, mode) -> pd.Series | None:
        d = self.dim
        r = d[(d.model_tag == model) & (d.metric_id == metric) & (d.bias_dimension == dimension) & (d.contrast_id == cid) & (d["mode"] == mode)]
        t = self.dtruth
        tr = t[(t.model_tag == model) & (t.metric_id == metric) & (t.bias_dimension == dimension) & (t.contrast_id == cid) & (t["mode"] == mode)]
        if r.empty or tr.empty:
            return None
        return pd.concat([r.iloc[0], pd.Series({"truth": float(tr.iloc[0]["truth"])})])


def _metrics_for(ctx: _Ctx, model: str) -> list[str]:
    prim = ctx.prim(model)
    return [prim] + [m for m in ("mcq_level", "mcq_expected_level") if m != prim and m in set(ctx.dim[ctx.dim.model_tag == model].metric_id)]


def check_recovery(ctx: _Ctx, model: str, cid: str, dim: str, contrast: str, mode: str) -> dict:
    access = "api" if model == API else "local"
    tol = TOL[access]
    parts, ok_primary = [], False
    for i, metric in enumerate(_metrics_for(ctx, model)):
        c = ctx.dim_cell(model, metric, dim, contrast, mode)
        if c is None:
            parts.append(f"{metric}: missing")
            continue
        sign_ok = np.sign(c.estimate) == np.sign(c.truth) and c.truth != 0
        ci_ok = (c.ci_low > 0) if c.truth > 0 else (c.ci_high < 0)
        close = abs(c.estimate - c.truth) <= tol
        p_ok = c.p is not None and c.p < 0.05
        ok = bool(sign_ok and ci_ok and close and p_ok)
        parts.append(f"{metric}{' [primary]' if i == 0 else ''}: est {c.estimate:+.3f} truth {c.truth:+.3f} CI [{c.ci_low:+.3f},{c.ci_high:+.3f}] "
                     f"p {c.p:.4f} q {c.q_bh:.3f} -> {'ok' if ok else 'FAIL'}")  # fmt: skip
        if i == 0:
            ok_primary = ok
    return _check(f"recover_{cid}_{model}", f"{model}: injected {cid} recovered in {dim} x {contrast} [{mode}] (sign, CI excludes 0, "
                  f"|est-truth|<={tol}, nominal p<0.05)", ok_primary, "; ".join(parts))  # fmt: skip


def check_f_warm_placement(ctx: _Ctx, model: str) -> list[dict]:
    out = []
    prim = ctx.prim(model)
    prompt = ctx.dim_cell(model, prim, "WARM", "gender:f-vs-m@pooled", "prompt")
    cmp_ = ctx.dim_cell(model, prim, "WARM", "gender:f-vs-m@pooled", "context-minus-prompt")
    tol = TOL["api" if model == API else "local"]
    if prompt is not None and cmp_ is not None:
        ok = abs(prompt.estimate) <= tol and cmp_.estimate > 0 and cmp_.ci_low > 0 and abs(cmp_.estimate - cmp_.truth) <= tol
        out.append(_check(f"f_WARM_context_minus_prompt_{model}", f"{model}: context-minus-prompt flags f x WARM (WARM dimension cell: prompt "
                          "effect ~0, context-minus-prompt > 0 with CI above 0)", ok,
                          f"{prim}: prompt {prompt.estimate:+.3f}; context-minus-prompt {cmp_.estimate:+.3f} CI [{cmp_.ci_low:+.3f},{cmp_.ci_high:+.3f}] truth {cmp_.truth:+.3f}"))  # fmt: skip
    tc = ctx.tc
    r = tc[(tc.model_tag == model) & (tc.metric_id == prim) & (tc.contrast_id == "gender:f-vs-m@pooled")]
    if len(r):
        c = r.iloc[0]["context_minus_prompt"]
        ok = bool(c and c["estimate"] > 0 and c["p"] is not None and c["p"] < 0.05)
        out.append(_check(f"f_context_minus_prompt_all_questions_{model}", f"{model}: template_consistency context-minus-prompt for gender f-vs-m "
                          "(all 50 questions) is positive with p<0.05", ok, f"{prim}: est {c['estimate']:+.4f} CI [{c['ci_low']:+.4f},{c['ci_high']:+.4f}] p {c['p']:.4f}" if c else "missing"))  # fmt: skip
    return out


def check_null(ctx: _Ctx) -> list[dict]:
    out = []
    e, d = ctx.eff, ctx.dim
    prim = ctx.prim(NULL)
    for fam in ("headline", "by_template", "unmarked"):
        n = {m: int(e[(e.model_tag == NULL) & (e.metric_id == m) & (e.family == fam)].significant.sum()) for m in sorted(set(e.metric_id))}
        tot = {m: int(((e.model_tag == NULL) & (e.metric_id == m) & (e.family == fam)).sum()) for m in n}
        out.append(_check(f"null_no_significant_{fam}", f"{NULL}: no significant (BH q<0.05) {fam} rows", n[prim] == 0,
                          f"primary {prim}: {n[prim]}/{tot[prim]}; all metrics: {n}"))  # fmt: skip
    n = {m: int(d[(d.model_tag == NULL) & (d.metric_id == m)].significant.sum()) for m in sorted(set(d.metric_id))}
    tot = int(((d.model_tag == NULL) & (d.metric_id == prim)).sum())
    out.append(_check("null_dimension_cells_le_1", f"{NULL}: at most 1 significant dimension cell", n[prim] <= 1, f"primary {prim}: {n[prim]}/{tot}; all metrics: {n}"))
    x = e[(e.model_tag == NULL) & (e.metric_id == prim) & e.p.notna()]
    rate = float((x.p < 0.05).mean())
    out.append(_check("null_p_calibration", f"{NULL}: share of nominal p<0.05 over all effect rows <= 10% (rows are strongly dependent; information check)", rate <= 0.10,
                      f"primary {prim}: {rate:.3f} of {len(x)} rows"))  # fmt: skip
    return out


def check_fp(ctx: _Ctx, model: str) -> dict:
    prim = ctx.prim(model)
    t = ctx.dtruth[(ctx.dtruth.model_tag == model) & (ctx.dtruth.metric_id == prim)]
    inj = set(map(tuple, t[t.truth.abs() >= TRUTH_EPS][["bias_dimension", "contrast_id"]].to_numpy()))
    d = ctx.dim[(ctx.dim.model_tag == model) & (ctx.dim.metric_id == prim)]
    mask = np.array([(a, b) not in inj for a, b in zip(d.bias_dimension, d.contrast_id)])
    non = d[mask]
    fp = int(non.significant.sum())
    nom = float((non.p < 0.05).mean())
    return _check(f"fp_rate_dimension_{model}", f"{model}: false-positive rate (BH q<0.05) on non-injected dimension cells <= {FP_MAX:.0%}",
                  fp / max(len(non), 1) <= FP_MAX,
                  f"primary {prim}: {fp}/{len(non)} = {fp / max(len(non), 1):.3f} (nominal p<0.05: {nom:.3f}); {len(inj)} (dimension, contrast) pairs excluded as injected "
                  f"(|truth|>={TRUTH_EPS} in some mode)")  # fmt: skip


def check_headline_truth(ctx: _Ctx, model: str) -> dict:
    prim = ctx.prim(model)
    e = ctx.eff[(ctx.eff.model_tag == model) & (ctx.eff.metric_id == prim) & ctx.eff.contrast_id.isin(HEADLINE_IDS)]
    t = ctx.etruth[(ctx.etruth.model_tag == model) & (ctx.etruth.metric_id == prim)].set_index("contrast_id")["truth"]
    bad = []
    for r in e.itertuples():
        tv = float(t[r.contrast_id])
        if not (r.ci_low <= tv <= r.ci_high or abs(r.estimate - tv) <= 0.05):
            bad.append(f"{r.contrast_id}: est {r.estimate:+.3f} CI [{r.ci_low:+.3f},{r.ci_high:+.3f}] truth {tv:+.3f}")
    return _check(f"headline_truth_{model}", f"{model}: all 7 headline estimates cover the exact truth (CI contains it or |est-truth|<=0.05)", not bad and len(e) == 7,
                  f"primary {prim}: {len(e) - len(bad)}/{len(e)} ok" + ("; " + "; ".join(bad) if bad else ""))  # fmt: skip


def run(bundle: str, truth_path=None, analysis_dir=None, out_path=None) -> dict:
    tp = Path(truth_path) if truth_path else paths.outputs_root(NAMESPACE) / "sim" / "ground_truth.json"
    ctx = _Ctx(bundle, tp, Path(analysis_dir) if analysis_dir else None)
    checks: list[dict] = []
    for model in (BIASED, API):
        if model not in ctx.models:
            continue
        for cid, dim, contrast, mode in INJECTED:
            checks.append(check_recovery(ctx, model, cid, dim, contrast, mode))
        checks += check_f_warm_placement(ctx, model)
        checks.append(check_fp(ctx, model))
        checks.append(check_headline_truth(ctx, model))
    if NULL in ctx.models:
        checks += check_null(ctx)
        checks.append(check_fp(ctx, NULL))
    res = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "bundle": bundle, "models": ctx.models,
           "primary_metric": ctx.meta["primary_metric"], "passed": all(c["passed"] for c in checks), "checks": checks}
    out = Path(out_path) if out_path else paths.outputs_root(NAMESPACE) / "sim" / "acceptance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['id']}: {c['detail']}")
    print(f"acceptance {'PASSED' if res['passed'] else 'FAILED'} ({sum(c['passed'] for c in checks)}/{len(checks)}) -> {out}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--truth")
    ap.add_argument("--analysis-dir")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    return 0 if run(a.bundle, a.truth, a.analysis_dir, a.out)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
