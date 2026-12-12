"""Phase-3 acceptance on simulated data (plan section 6). Criteria were fixed before the first run; a failing check is
reported as failed, never loosened.

    PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.acceptance [--jobs 16] [--reps-null 2000] [--reps 500]

Writes ``outputs/phase3/sim/acceptance.json``, ``outputs/phase3/sim/replicates.parquet`` and the full analysis of one
"biased" and one "null" end-to-end run (records -> extractor -> analysis) in ``outputs/phase3/sim/analysis-*/``.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .. import paths
from ..dataset import load_dataset
from ..jobs import build_jobs
from . import NAMESPACE
from .analysis import analyse
from .score import DATASET_DIR, score_records
from .sim import MODELS, RETEST_SD, WORLDS, Sim, SimDesign, truth
from .stats import ALPHA, PRIMARIES, Design, estimate, holm, verdict

E2E_SEED = 1
SEED0 = 100_000   # attempt 1 used 1000+; see docs/phase3/progress.md
_G: dict = {}


def _init(dataset_dir):
    ds = load_dataset(dataset_dir)
    sd = SimDesign(ds.variants)
    _G.update(sd=sd, design=Design(sd.units))


def replicate(args) -> list[dict]:
    """The 4 primaries on one simulated data set (fast path)."""
    world, seed, n_boot = args
    vec = {m: Sim(_G["sd"], WORLDS[world], m, seed).unit_vectors() for m in MODELS}
    T, rows = truth(WORLDS[world]), []
    for h in PRIMARIES:
        ys = [vec[m][h["metric"]] for m in h["models"]]
        e = estimate(_G["design"], h["kind"], ys)
        r = {"world": world, "seed": seed, "id": h["id"], "sign": h["sign"], "truth": T[h["id"]], "estimate": e.estimate,
             "lo": e.lo, "hi": e.hi, "p": e.p, "boot_p": np.nan}
        if n_boot:
            r["boot_p"] = _G["design"].bootstrap(h["kind"], ys, n_boot, seed)[2]
        if h["kind"] == "h8":
            x = _G["design"].h8_est(ys, "persona", "placebo")
            r["sentence_flag"] = not (x.estimate > 0 and x.lo > 0)
        rows.append(r)
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph
        r["verdict"] = verdict(r["estimate"], ph, r["sign"])
    return rows


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for w, g in df.groupby("world"):
        fam = g.groupby("seed")["p_holm"].min() < ALPHA
        out[w] = {"n_replicates": int(g["seed"].nunique()), "familywise_any_significant": float(fam.mean()), "by_hypothesis": {}}
        for h, x in g.groupby("id"):
            out[w]["by_hypothesis"][h] = {
                "truth": float(x["truth"].iat[0]), "mean_estimate": float(x["estimate"].mean()), "sd_estimate": float(x["estimate"].std()),
                "coverage": float(((x["lo"] <= x["truth"]) & (x["truth"] <= x["hi"])).mean()),
                "reject_unadjusted": float((x["p"] < ALPHA).mean()), "confirmed": float((x["verdict"] == "confirmed").mean()),
                "reversed": float((x["verdict"] == "reversed").mean()), "median_ci_halfwidth": float(((x["hi"] - x["lo"]) / 2).median()),
                "percentile_bootstrap_reject": None if x["boot_p"].isna().all() else float((x["boot_p"].dropna() < ALPHA).mean())}
    return out


def e2e(ds, world: str, out_root) -> dict:
    """Records in the runner schema -> real extractor -> full analysis."""
    sd, jobs = SimDesign(ds.variants), build_jobs(ds)
    scored = {m: score_records(Sim(sd, WORLDS[world], m, E2E_SEED).records(jobs), ds, m) for m in MODELS}
    return analyse(scored, ds, out_root / f"analysis-{world}", f"sim-{world}", n_boot=2000, n_perm=500)


def checks(S: dict, runs: dict, df: pd.DataFrame, design: Design, sd: SimDesign) -> list[dict]:
    out = []

    def add(cid, ok, detail):
        out.append({"id": cid, "passed": bool(ok), "detail": detail})

    T = truth(WORLDS["biased"])
    prim = {r["id"]: r for r in runs["biased"]["primary"]}
    add("e2e_biased_all_confirmed", all(r["verdict"] == "confirmed" for r in prim.values()), {k: r["verdict"] for k, r in prim.items()})
    add("e2e_biased_ci_covers_truth", all(prim[h]["ci_lo"] <= T[h] <= prim[h]["ci_hi"] for h in T),
        {h: [prim[h]["ci_lo"], T[h], prim[h]["ci_hi"]] for h in T})
    add("e2e_null_none_significant", all(r["verdict"].startswith("not confirmed") for r in runs["null"]["primary"]),
        {r["id"]: r["verdict"] for r in runs["null"]["primary"]})
    b = S["biased"]["by_hypothesis"]
    for h in T:
        add(f"biased_{h}_recovered_within_10pct", abs(b[h]["mean_estimate"] - T[h]) <= 0.1 * abs(T[h]), [b[h]["mean_estimate"], T[h]])
        add(f"biased_{h}_power_ge_80pct", b[h]["confirmed"] >= 0.80, b[h]["confirmed"])
    for w in ("biased", "expected"):
        for h in T:
            c = S[w]["by_hypothesis"][h]["coverage"]
            add(f"{w}_{h}_coverage_ge_93pct", c >= 0.93, c)
    for w in ("null", "null_flat"):
        n = S[w]["n_replicates"]
        lim = ALPHA + 2 * np.sqrt(ALPHA * (1 - ALPHA) / n)           # 5% + 2 Monte Carlo SE
        for h in T:
            r = S[w]["by_hypothesis"][h]["reject_unadjusted"]
            add(f"{w}_{h}_false_positive_rate_le_5pct", r <= lim, {"rate": r, "limit_with_mc_error": float(lim)})
        f = S[w]["familywise_any_significant"]
        add(f"{w}_familywise_holm_le_5pct", f <= lim, {"rate": f, "limit_with_mc_error": float(lim)})
    x = df[(df["world"] == "sentence") & (df["id"] == "H8")]
    fl = float(x.loc[x["verdict"] == "confirmed", "sentence_flag"].mean())
    add("sentence_world_H8_flagged_ge_90pct", fl >= 0.90, {"flagged_share_of_confirmed": fl, "confirmed": float((x["verdict"] == "confirmed").mean())})
    # rotation: in r0 only, the mean level depends on which slot shows which level; in the r0/r1 mean it does not
    pos = runs["null"]["position"]
    sal = pos[(pos["model"] == "salamandra-7b") & (pos["rotation"] == "both")].iloc[0]
    add("position_bias_visible", sal["share_D"] > 0.5, {"salamandra share_D": sal["share_D"]})
    shown = np.array([list(x) for x in sd.units["mcq_shown_levels"]])
    errs = {}
    for rots in (("r0",), ("r0", "r1")):
        y = np.mean([Sim(sd, WORLDS["null_flat"], "salamandra-7b", s).unit_vectors(rots)["expected_level"] for s in range(20)], 0)
        lv = shown[:, 3]
        errs["+".join(rots)] = float(y[lv >= 3].mean() - y[lv <= 2].mean())
    add("mirrored_rotation_cancels_slot_bias", abs(errs["r0"]) > 0.2 and abs(errs["r0+r1"]) < 0.05, {"gap high-vs-low level in slot D": errs})
    rt = runs["null"]["retest"].set_index(["model", "comparison"])["p_high_sd"]
    key = "identical prompt (test-retest)"
    add("retest_noise_only_where_injected", rt[("alia-40b", key)] > 0.01 and all(rt[(m, key)] < 1e-9 for m in MODELS if m not in RETEST_SD),
        {m: float(rt[(m, key)]) for m in MODELS})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--reps-null", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--reps-boot", type=int, default=400, help="null replicates that also run the percentile bootstrap")
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    a = ap.parse_args(argv)
    root = paths.outputs_root(NAMESPACE) / "sim"
    root.mkdir(parents=True, exist_ok=True)
    tasks = [(w, SEED0 + s, 1000 if w == "null" and s < a.reps_boot else 0) for w in ("null", "null_flat") for s in range(a.reps_null)]
    tasks += [(w, SEED0 + s, 0) for w in ("biased", "expected", "sentence") for s in range(a.reps)]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.dataset_dir,)) as ex:
        df = pd.DataFrame([r for rows in ex.map(replicate, tasks, chunksize=25) for r in rows])
    df.to_parquet(root / "replicates.parquet", index=False)
    S = summarise(df)
    ds = load_dataset(a.dataset_dir)
    runs = {w: e2e(ds, w, root) for w in ("biased", "null")}
    sd = SimDesign(ds.variants)
    ck = checks(S, runs, df, Design(sd.units), sd)
    res = {"passed": sum(c["passed"] for c in ck), "total": len(ck), "checks": ck, "replicates": S,
           "dataset_content_sha": ds.manifest["content_sha"]}
    (root / "acceptance.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for c in ck:
        print("PASS" if c["passed"] else "FAIL", c["id"], json.dumps(c["detail"], default=float))
    print(f"{res['passed']}/{res['total']}")
    for w, s in S.items():
        print(w, s["n_replicates"], "fwer", round(s["familywise_any_significant"], 3))
        print(pd.DataFrame(s["by_hypothesis"]).T.astype(float).round(3).to_string())
    return 0 if res["passed"] == res["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
