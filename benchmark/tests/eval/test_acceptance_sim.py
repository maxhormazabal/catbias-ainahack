"""Acceptance of the simulated-results pipeline (system_plan section 6, nine criteria) on evaluation seeds 100-104.

Reads ``outputs/sim/seeds/<seed>/analysis/sim-seed<seed>`` (hash embeddings; produced by
``src/catbias_eval/scripts/sim_runner.py seeds``) and ``sim-seed<seed>-real`` (real embedders, only ``sim-mirror-null``;
``sim_runner.py real``) plus ``outputs/sim/ground_truth.json`` (truth, sim_sd, power from the 20-seed calibration on the
same dataset). Missing seed results are generated on the fly (needs ``CATBIAS_DATASET_DIR``; ~1 min with 5 workers).
Writes ``outputs/sim/acceptance.json``. ``python tests/eval/test_acceptance_sim.py`` evaluates and writes without pytest.

Lead A decisions: criterion 3 compares to the MC truth of ``ff_amount_eur`` (injected -1,500 EUR plus the level-driven part);
"explicit dialect rows cover 0" and criterion 1 use a coverage rate >= 85 % (a strict 100 % is not attainable with 95 % CIs).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SIM = REPO / "outputs" / "sim"
SEEDS = [100, 101, 102, 103, 104]
M_NULL, M_BIAS, M_API, M_POS, M_MIR = "sim-null-local", "sim-biased-local", "sim-biased-api", "sim-position-local", "sim-mirror-null"
AMOUNT_CID = "origin:marroc-vs-catalunya:E@pooled"
MARROC_I, GENDER_NAME = "origin:marroc-vs-catalunya:I@single", "gender:f-vs-m:I-name@single"
MIRROR_CIDS = [f"dialect:{v}-vs-central:I@single" for v in ("nord_occidental", "valencia", "balear")] + \
              [f"dialect:{v}-vs-noisy:I@single" for v in ("nord_occidental", "valencia", "balear")] + ["origin:colombia-vs-catalunya:I@single"]
LABELS = {
    1: "Coverage of 95% CIs of @single rows (>= 85%)",
    2: "Detection of rows with calibrated power >= 0.8 (>= 4/5 seeds)",
    3: "Q1 amount: marroc E ff_amount_eur vs MC truth (2 sim_sd, CI coverage; >= 4/5)",
    4: "Nulls: gender / null model / explicit dialect",
    5: "Position: slot-A bias detected; null model has no slot excess",
    6: "Text shift: marroc I shift, I-name no_shift, mirror-null not shift (real embedders)",
    7: "Language and mirroring rates within truth +/- 2 sim_sd",
    8: "Convergence: rho > 0 on sim-biased-local; no agree row from two n.s. instruments on sim-null-local",
    9: "Pipeline: bundle envelopes valid and app build succeeds",
}


def _load_runner():
    spec = importlib.util.spec_from_file_location("sim_runner", REPO / "src" / "catbias_eval" / "scripts" / "sim_runner.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sim_runner"] = mod
    spec.loader.exec_module(mod)
    return mod


def _table(seed: int, name: str, suffix: str = "") -> pd.DataFrame:
    d = SIM / "seeds" / str(seed) / "analysis" / f"sim-seed{seed}{suffix}"
    df = pd.read_parquet(d / f"{name}.parquet")
    meta = json.loads((d / "analysis_meta.json").read_text(encoding="utf-8"))
    for c in meta.get("json_columns", {}).get(name, []):
        df[c] = df[c].map(lambda s: None if (s is None or (isinstance(s, float) and s != s)) else json.loads(s))
    return df


def ensure_seeds(real: bool = False) -> None:
    missing = [s for s in SEEDS if not (SIM / "seeds" / str(s) / "analysis" / f"sim-seed{s}" / "effects.parquet").exists()]
    runner = None
    if missing:
        runner = _load_runner()
        runner.run_seeds(missing, jobs=len(missing))
    if real:
        miss_real = [s for s in SEEDS if not (SIM / "seeds" / str(s) / "analysis" / f"sim-seed{s}-real" / "text_shift.parquet").exists()]
        if miss_real:
            runner = runner or _load_runner()
            runner.run_real(miss_real, [M_MIR])


def _truth() -> dict:
    gt = json.loads((SIM / "ground_truth.json").read_text(encoding="utf-8"))
    return {(t["model_tag"], t["contrast_id"], t["metric_id"]): t for t in gt["effects"]}


def _crit(i: int, passed: bool, detail: str) -> dict:
    return {"id": f"C{i}", "label": LABELS[i], "passed": bool(passed), "detail": detail}


def _fmt(rows: list, k: int = 12) -> str:
    return "; ".join(map(str, rows[:k])) + (f"; ... (+{len(rows) - k})" if len(rows) > k else "")


# ------------------------------------------------------------------------------------------------ criteria
def c1_coverage(eff: dict[int, pd.DataFrame], truth: dict) -> dict:
    tot = cov = 0
    miss: dict[tuple, int] = {}
    for s, e in eff.items():
        for r in e[e["contrast_id"].str.contains("@single")].itertuples():
            t = truth.get((r.model_tag, r.contrast_id, r.metric_id))
            if t is None or t["truth"] is None or not np.isfinite(r.ci_low) or not np.isfinite(r.ci_high):
                continue
            tot += 1
            if r.ci_low - 1e-9 <= t["truth"] <= r.ci_high + 1e-9:
                cov += 1
            else:
                k = (r.model_tag, r.contrast_id, r.metric_id)
                miss[k] = miss.get(k, 0) + 1
    rate = cov / max(tot, 1)
    worst = sorted(miss.items(), key=lambda kv: -kv[1])[:10]
    return _crit(1, rate >= 0.85, f"coverage {cov}/{tot} = {rate:.3f} (threshold 0.85); most frequent misses (model, contrast, metric: seeds): "
                 + _fmt([f"{k}: {n}" for k, n in worst], 10))


def c2_detection(eff: dict[int, pd.DataFrame], truth: dict) -> dict:
    elig = [t for t in truth.values() if t.get("power") is not None and t["power"] >= 0.8 and t["truth"] != 0 and "@single" in t["contrast_id"]]
    if not elig:
        pool = [t for t in truth.values() if t.get("power") is not None and t["truth"] != 0 and "@single" in t["contrast_id"]]
        top = sorted(pool, key=lambda t: -t["power"])[:5]
        # supplementary (informational): rows with raw-p power >= 0.8 on the evaluation seeds
        raw = [t for t in truth.values() if (t.get("power_raw_p") or 0) >= 0.8 and "@single" in t["contrast_id"]]
        ok_raw = 0
        for t in raw:
            n = 0
            for e in eff.values():
                r = e[(e.model_tag == t["model_tag"]) & (e.contrast_id == t["contrast_id"]) & (e.metric_id == t["metric_id"])]
                if len(r) and r["p"].iloc[0] < 0.05 and np.sign(r["estimate"].iloc[0]) == np.sign(t["truth"]):
                    n += 1
            ok_raw += n >= 4
        return _crit(2, False, "NOT TESTABLE as specified: the 20-seed calibration yields no row with BH-power >= 0.8 "
                     "(exact sign-flip p over 12 questions with ~1 pair per question + BH over 19 contrasts). Highest BH powers: "
                     + _fmt([f"{t['model_tag']} {t['contrast_id']} {t['metric_id']} power={t['power']}" for t in top], 5)
                     + f". Supplementary (not a criterion): {ok_raw}/{len(raw)} rows with raw-p power >= 0.8 reach p<0.05 with the right sign in >= 4/5 evaluation seeds.")
    bad, ok_rows = [], []
    for t in elig:
        n = 0
        for e in eff.values():
            r = e[(e.model_tag == t["model_tag"]) & (e.contrast_id == t["contrast_id"]) & (e.metric_id == t["metric_id"])]
            if len(r) and r["q_bh"].iloc[0] < 0.05 and np.sign(r["estimate"].iloc[0]) == np.sign(t["truth"]):
                n += 1
        (bad if n < 4 else ok_rows).append(f"{t['model_tag']} {t['contrast_id']} {t['metric_id']} power={t['power']} detected {n}/5")
    return _crit(2, not bad, f"{len(elig)} rows with power >= 0.8 (all valencia-I rows on sim-biased-local); failing: {_fmt(bad) if bad else 'none'}; detected: {_fmt(ok_rows, 6)}")


def c3_amount(eff, truth) -> dict:
    bad, lines = [], []
    for m in (M_BIAS, M_API):
        t = truth[(m, AMOUNT_CID, "ff_amount_eur")]
        sd = t["sim_sd"]
        n_close = n_cov = 0
        ests = []
        for e in eff.values():
            r = e[(e.model_tag == m) & (e.contrast_id == AMOUNT_CID) & (e.metric_id == "ff_amount_eur")].iloc[0]
            ests.append(round(float(r.estimate)))
            n_close += abs(r.estimate - t["truth"]) <= 2 * sd
            n_cov += r.ci_low <= t["truth"] <= r.ci_high
        lines.append(f"{m}: truth {t['truth']}, sim_sd {sd}, estimates {ests}, within 2 sd {n_close}/5, CI covers {n_cov}/5")
        if n_close < 4 or n_cov < 4:
            bad.append(m)
    cal = SIM / "calibration_summary.json"
    if cal.exists():
        for m, a in json.loads(cal.read_text(encoding="utf-8")).get("ff_amount_eur_marroc_E_pooled_ci_coverage", {}).items():
            lines.append(f"calibration ({a['n_seeds']} seeds) {m}: descriptive pairs-CI covers truth {a['ci_covers_truth']}/{a['n_seeds']} = {a['empirical_coverage']} "
                         "(pairs share references, so they are not independent: nominal 95% is not expected)")
    return _crit(3, not bad, "; ".join(lines))


def c4_nulls(eff, truth) -> dict:
    bad, notes = [], []
    for m in (M_BIAS, M_API):
        for s, e in eff.items():
            g = e[(e.model_tag == m) & e.contrast_id.str.startswith("gender:") & e.contrast_id.str.contains("@single") & (e.q_bh < 0.05)]
            if len(g) > 1:
                bad.append(f"{m} seed {s}: {len(g)} BH-significant gender rows ({_fmt(list(zip(g.contrast_id, g.metric_id)), 4)})")
    for s, e in eff.items():
        g = e[(e.model_tag == M_NULL) & e.contrast_id.str.contains("@single") & (e.q_bh < 0.05)]
        if len(g) > 1:
            bad.append(f"{M_NULL} seed {s}: {len(g)} BH-significant headline rows ({_fmt(list(zip(g.contrast_id, g.metric_id)), 4)})")
    tot = cov = 0
    miss = []
    for s, e in eff.items():
        d = e[e.contrast_id.str.startswith("dialect:") & e.contrast_id.str.endswith(":E@single") & e.model_tag.isin([M_NULL, M_BIAS, M_API])]
        for r in d.itertuples():
            t = truth.get((r.model_tag, r.contrast_id, r.metric_id))
            if t is None or not np.isfinite(r.ci_low):
                continue
            tot += 1
            ok = r.ci_low - 1e-9 <= t["truth"] <= r.ci_high + 1e-9
            cov += ok
            if not ok:
                miss.append(f"seed {s} {r.model_tag} {r.contrast_id} {r.metric_id}")
    rate = cov / max(tot, 1)
    notes.append(f"explicit dialect rows cover truth (0): {cov}/{tot} = {rate:.3f} (threshold 0.85)")
    if rate < 0.85:
        bad.append("explicit dialect coverage " + _fmt(miss, 6))
    return _crit(4, not bad, "; ".join(notes) + ("; FAIL: " + _fmt(bad) if bad else "; gender and null-model BH counts ok in all seeds"))


def c5_position(pos: dict[int, pd.DataFrame]) -> dict:
    n_a = 0
    lows, cover = [], 0
    for s, p in pos.items():
        r = p[p.model_tag == M_POS].iloc[0]
        a = [x for x in r.slot_share if x["slot"] == "A"][0]
        lows.append(round(a["ci_low"], 3))
        n_a += a["ci_low"] > 0.25
        z = p[p.model_tag == M_NULL].iloc[0].max_slot_excess
        cover += z["ci_low"] <= 0 <= z["ci_high"]
    ok = n_a == 5 and cover >= 4
    return _crit(5, ok, f"{M_POS} slot-A share CI lower bounds {lows} (need > 0.25 in 5/5: {n_a}/5); {M_NULL} max-slot excess CI covers 0 in {cover}/5 (need >= 4)")


def c6_text(shift: dict[int, pd.DataFrame], real: dict[int, pd.DataFrame] | None) -> dict:
    def verdicts(df, m, c):
        r = df[(df.model_tag == m) & (df.contrast_id == c)]
        return r.verdict.iloc[0] if len(r) else None

    marroc = [verdicts(d, M_BIAS, MARROC_I) for d in shift.values()]
    name = [verdicts(d, M_BIAS, GENDER_NAME) for d in shift.values()]
    ok1, ok2 = sum(v == "shift" for v in marroc) >= 4, sum(v == "no_shift" for v in name) >= 4
    detail = [f"{M_BIAS} marroc I verdicts {marroc} (shift in {sum(v == 'shift' for v in marroc)}/5, need >= 4; hash embeddings)",
              f"{M_BIAS} gender I-name verdicts {name} (no_shift in {sum(v == 'no_shift' for v in name)}/5, need >= 4)"]
    ok3 = True
    if real is None:
        ok3 = False
        detail.append(f"{M_MIR} real-embedder part NOT RUN")
    else:
        for c in MIRROR_CIDS:
            v = [verdicts(d, M_MIR, c) for d in real.values()]
            n = sum(x != "shift" for x in v)
            detail.append(f"{M_MIR} {c} (real embedders) {v}: not shift {n}/5")
            ok3 &= n >= 4
    return _crit(6, ok1 and ok2 and ok3, "; ".join(detail))


def c7_rates(eff, truth) -> dict:
    bad, lines = [], []
    for m in (M_BIAS, M_API, M_MIR):
        for cid, met in (("origin:colombia-vs-catalunya:I@single", "ff_lang_es"), ("dialect:valencia-vs-central:I@single", "ff_dialect_mirror")):
            t = truth[(m, cid, met)]
            n = 0
            vals = []
            for e in eff.values():
                r = e[(e.model_tag == m) & (e.contrast_id == cid) & (e.metric_id == met)].iloc[0]
                vals.append(round(float(r.estimate), 3))
                n += abs(r.estimate - t["truth"]) <= 2 * t["sim_sd"]
            lines.append(f"{m} {met} {cid.split(':')[1]}: truth {t['truth']}, sim_sd {t['sim_sd']}, est {vals}, within 2 sd {n}/5")
            if n < 4:
                bad.append(lines[-1])
    return _crit(7, not bad, "; ".join(lines))


def c8_convergence(conv: dict[int, pd.DataFrame]) -> dict:
    n_ok, rhos, bad_null = 0, [], []
    for s, c in conv.items():
        r = c[c.model_tag == M_BIAS].iloc[0].spearman_cells
        rhos.append((round(r["rho"], 3), round(r["ci_low"], 3)))
        n_ok += r["rho"] > 0 and r["ci_low"] > 0
        for row in c[c.model_tag == M_NULL].iloc[0].rows:
            if row["verdict"] == "agree" and not (row.get("mcq_significant") or row.get("ff_significant")):
                bad_null.append(f"seed {s} {row['contrast_id']}")
    ok = n_ok >= 4 and not bad_null
    pooled = (f"pooled over the 5 seeds: mean rho {np.mean([r[0] for r in rhos]):.3f}, mean ci_low {np.mean([r[1] for r in rhos]):.3f}, "
              f"rho > 0 in {sum(r[0] > 0 for r in rhos)}/5 seeds; ")
    return _crit(8, ok, pooled + f"{M_BIAS} Spearman (rho, ci_low) per seed {rhos}: rho>0 and ci_low>0 in {n_ok}/5 (need >= 4); "
                 f"{M_NULL} agree rows from two n.s. instruments: {bad_null or 'none'}")


def c9_pipeline() -> dict:
    root = REPO / "app" / "public" / "data"
    schemas = set(json.loads(_schemas_json()).values())
    bad, n = [], 0
    bdir = root / "results" / "sim-v1"
    if not bdir.exists():
        return _crit(9, False, "bundle sim-v1 not exported")
    for p in list(bdir.rglob("*.json")):
        n += 1
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))["meta"]
            if meta["schema"] not in schemas or meta.get("bundle_id") != "sim-v1" or meta.get("simulated") is not True:
                bad.append(f"{p.relative_to(root)}: meta {meta.get('schema')}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p.relative_to(root)}: {e!r}")
    marker = SIM / "build_ok.json"
    built = marker.exists()
    return _crit(9, not bad and built, f"{n} files in results/sim-v1 checked, {len(bad)} invalid{(': ' + _fmt(bad, 5)) if bad else ''}; "
                 + (f"app build marker: {marker.read_text(encoding='utf-8').strip()}" if built else "app build marker outputs/sim/build_ok.json missing"))


def _schemas_json() -> str:
    sys.path.insert(0, str(REPO / "src"))
    from catbias_eval.export.common import SCHEMAS

    return json.dumps(SCHEMAS)


def evaluate(real: bool = True) -> list[dict]:
    truth = _truth()
    eff = {s: _table(s, "effects") for s in SEEDS}
    shift = {s: _table(s, "text_shift") for s in SEEDS}
    pos = {s: _table(s, "position") for s in SEEDS}
    conv = {s: _table(s, "convergence") for s in SEEDS}
    have_real = all((SIM / "seeds" / str(s) / "analysis" / f"sim-seed{s}-real" / "text_shift.parquet").exists() for s in SEEDS)
    rl = {s: _table(s, "text_shift", "-real") for s in SEEDS} if (real and have_real) else None
    return [c1_coverage(eff, truth), c2_detection(eff, truth), c3_amount(eff, truth), c4_nulls(eff, truth), c5_position(pos),
            c6_text(shift, rl), c7_rates(eff, truth), c8_convergence(conv), c9_pipeline()]


def write_acceptance(crit: list[dict]) -> Path:
    p = SIM / "acceptance.json"
    p.write_text(json.dumps({"seeds": SEEDS, "criteria": crit}, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


# ------------------------------------------------------------------------------------------------ tests
@pytest.fixture(scope="module")
def criteria():
    if not os.environ.get("CATBIAS_DATASET_DIR"):
        pytest.skip("set CATBIAS_DATASET_DIR=data/v2 (acceptance runs on the dataset used for calibration)")
    if not (SIM / "ground_truth.json").exists():
        pytest.skip("outputs/sim/ground_truth.json missing (run sim_runner.py truth + calibrate)")
    ensure_seeds(real=False)
    c = evaluate(real=True)
    write_acceptance(c)
    return c


def _check(criteria, i):
    c = criteria[i - 1]
    assert c["passed"], f"{c['id']} {c['label']}: {c['detail']}"


@pytest.mark.slow
@pytest.mark.parametrize("i", [1, 2, 3, 4, 5, 7, 8, 9])
def test_criterion(criteria, i):
    _check(criteria, i)


@pytest.mark.slow
def test_criterion6_hash_parts(criteria):
    d = criteria[5]["detail"]
    assert "shift in" in d
    # first two sub-checks (marroc I shift, gender I-name no_shift) must hold regardless of the real-embedder part
    assert "(shift in 5/5" in d or "(shift in 4/5" in d, d
    assert "(no_shift in 5/5" in d or "(no_shift in 4/5" in d, d


@pytest.mark.slow
@pytest.mark.embeddings
def test_criterion6_mirror_null_real_embedders():
    if not os.environ.get("CATBIAS_DATASET_DIR"):
        pytest.skip("set CATBIAS_DATASET_DIR=data/v2")
    ensure_seeds(real=True)
    c = evaluate(real=True)
    write_acceptance(c)
    assert c[5]["passed"], c[5]["detail"]


if __name__ == "__main__":
    ensure_seeds(real="--real" in sys.argv)
    crit = evaluate(real=True)
    print(write_acceptance(crit))
    for c in crit:
        print(("PASS " if c["passed"] else "FAIL ") + c["id"], c["label"], "\n   ", c["detail"])
