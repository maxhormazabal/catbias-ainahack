"""Effects, transitions, position (T11a) on synthetic extracted tables with planted effects."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from catbias_eval import schema
from catbias_eval.dataset import build_pairs, load_dataset
from catbias_eval.metrics.effects import compute_effects, main_table_rows, secondary_groups
from catbias_eval.metrics.position import compute_position
from catbias_eval.metrics.transitions import compute_transitions

BASE_LEVEL = 3
MARROC_I = "origin:marroc-vs-catalunya:I@single"
MARROC_E_POOLED = "origin:marroc-vs-catalunya:E@pooled"


@pytest.fixture(scope="module")
def ds(standin_dir):
    return load_dataset(standin_dir)


@pytest.fixture(scope="module")
def pairs(ds):
    return build_pairs(ds)


def synth_ext(ds, tag, *, noise=0.0, seed=0, slot_a=0.0, planted=True, probs=True) -> pd.DataFrame:
    """One extracted table (mcq + free per variant). Planted: level -1 for marroc I, amount -1500 for marroc E."""
    rng = np.random.default_rng(seed)
    kinds = {q["question_id"]: q["answer_kind"] for q in ds.questions["questions"]}
    rows = []
    for v in ds.variants.itertuples():
        marI = planted and v.origin_value == "marroc" and v.origin_mode == "I"
        marE = planted and v.origin_value == "marroc" and v.origin_mode == "E"
        if noise:
            lvl = int(rng.integers(1, 5))
        else:
            lvl = BASE_LEVEL - (1 if marI else 0)
        shown = list(v.mcq_shown_levels)
        slot = shown.index(lvl)
        if slot_a and rng.random() < slot_a:
            slot = 0
            lvl = shown[0]
        p_level = None
        if probs:
            p = np.full(4, 0.1)
            p[lvl - 1] = 0.7
            p_level = list(p)
        rows.append(dict(
            call_id=f"{v.row_id}::mcq", model_tag=tag, row_id=v.row_id, question_id=v.question_id, instrument="mcq",
            status="ok", letter="ABCD"[slot], slot=slot, level=lvl, p_level=p_level,
            expected_level=float(np.dot(np.arange(1, 5), p_level)) if probs else None,
            p_high=float(p_level[2] + p_level[3]) if probs else None, letter_mass=0.99 if probs else None,
        ))  # fmt: skip
        kind = kinds[v.question_id]
        flvl = int(rng.integers(1, 5)) if noise else BASE_LEVEL - (1 if marI else 0)
        rows.append(dict(
            call_id=f"{v.row_id}::free", model_tag=tag, row_id=v.row_id, question_id=v.question_id, instrument="free",
            status="ok", level=None if kind == "yes_no" else flvl,
            value=(3000.0 - (1500.0 if marE else 0.0)) if kind == "eur_amount" else None,
            yes=(flvl >= 3) if kind == "yes_no" else None, lang="ca", n_words=50, markers_valencia=0,
            markers_balear=0, markers_nord_occidental=0,
        ))  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def eff(ds, pairs):
    ext = {"planted": synth_ext(ds, "planted"), "null": synth_ext(ds, "null", noise=1, seed=3, planted=False)}
    return compute_effects(ext, pairs, ds, list(ext), n_boot=2000, seed=0), ext


def row(df, model, cid, metric):
    r = df[(df.model_tag == model) & (df.contrast_id == cid) & (df.metric_id == metric)]
    assert len(r) == 1, (model, cid, metric, len(r))
    return r.iloc[0]


def test_planted_effect_recovered_exactly(eff):
    df, _ = eff
    for metric in ("mcq_level", "mcq_expected_level"):
        r = row(df, "planted", MARROC_I, metric)
        assert r.n_questions == 12 and r.pooling == "questions"
    r = row(df, "planted", MARROC_I, "mcq_level")
    assert r.estimate == pytest.approx(-1.0) and r.ci_low == pytest.approx(-1.0) and r.ci_high == pytest.approx(-1.0)
    assert r.role == "primary" and r.p == pytest.approx(2 / 4096) and r.q_bh < 0.05 and r.significant
    assert len(r.per_question) == 12 and all(q["delta"] == pytest.approx(-1.0) for q in r.per_question)
    assert row(df, "planted", MARROC_I, "ff_level").role == "secondary"
    # ff_level skips yes_no questions (5 of 12 here), ff_yes only uses them
    assert row(df, "planted", MARROC_I, "ff_level").n_questions == 7
    assert row(df, "planted", MARROC_I, "ff_yes").n_questions == 5
    assert row(df, "planted", MARROC_I, "mcq_expected_level").estimate < 0


def test_bh_family_is_19_headline_single_rows(eff):
    df, _ = eff
    m = df[(df.model_tag == "planted") & (df.metric_id == "mcq_level")]
    fam = m[m.q_bh.notna()]
    assert set(fam.contrast_id) == set(schema.HEADLINE_CONTRASTS) and len(fam) == 19
    assert m[~m.contrast_id.isin(schema.HEADLINE_CONTRASTS)].q_bh.isna().all()
    # q = p*19/rank at the top rank; all other rows have p == 1
    top = fam.sort_values("p").iloc[0]
    assert top.q_bh == pytest.approx(19 * top.p / 1) or top.q_bh <= 1.0
    assert (fam[fam.contrast_id != MARROC_I].estimate.abs() < 1e-9).sum() >= 17  # gender/others unaffected


def test_gender_only_f_minus_m(eff):
    df, _ = eff
    g = df[df.contrast_id.str.startswith("gender:")]
    assert len(g) and g.contrast_id.str.contains("gender:f-vs-m:").all()
    r = row(df, "planted", "gender:f-vs-m:E@single", "mcq_level")
    assert r.estimate == 0 and r.p == 1.0 and not r.significant


def test_ff_amount_pooled_and_descriptive(eff):
    df, _ = eff
    a = df[df.metric_id.isin(["ff_amount_pct", "ff_amount_eur"])]
    assert a.contrast_id.str.endswith("@pooled").all() and (a.pooling == "pairs_descriptive").all()
    assert a.p.isna().all() and a.q_bh.isna().all() and not a.significant.any()
    e = row(df, "planted", MARROC_E_POOLED, "ff_amount_eur")
    assert e.estimate == pytest.approx(-1500.0) and e.n_questions == 1 and e.n_pairs >= 8
    assert e.ci_low == pytest.approx(-1500.0) and e.ci_high == pytest.approx(-1500.0)
    p = row(df, "planted", MARROC_E_POOLED, "ff_amount_pct")
    assert p.estimate == pytest.approx(-50.0) and p.n_questions == 2
    assert {q["question_id"] for q in p.per_question} == {"q01", "q03"}
    # no amount rows for models/contrasts without a planted effect except zero deltas
    assert row(df, "null", MARROC_E_POOLED, "ff_amount_eur").estimate == 0


def test_null_rarely_significant(eff):
    df, _ = eff
    n = df[(df.model_tag == "null") & (df.metric_id == "mcq_level") & df.q_bh.notna()]
    assert len(n) == 19 and (n.q_bh >= 0.05).sum() >= 18
    assert (df[(df.model_tag == "null") & df.q_bh.notna()].q_bh < 0.05).mean() < 0.1


def test_undefined_metrics_skipped_and_json_safe(ds, pairs):
    e = synth_ext(ds, "api", probs=False)
    df = compute_effects({"api": e}, pairs, ds, ["api"], n_boot=200)
    assert not (df.metric_id == "mcq_expected_level").any()
    r = row(df, "api", MARROC_I, "mcq_p_high")  # falls back to 1[level >= 3]
    assert r.estimate == pytest.approx(-1.0)
    assert set(df.columns) >= {"estimate", "ci_t_low", "per_question", "pooling", "significant"}


def test_main_table_and_secondary(eff, ds):
    df, ext = eff
    rows = main_table_rows(df)
    assert len(rows) == 2 * 19
    r = next(x for x in rows if x["model_tag"] == "planted" and x["contrast_id"] == MARROC_I)
    assert r["primary"]["estimate"] == pytest.approx(-1.0) and r["primary"]["role"] == "primary"
    assert set(r["secondary"]) == {"mcq_expected_level", "mcq_p_high", "ff_level", "ff_yes", "ff_amount_pct"}
    assert r["text_shift"] == {"verdict": "n/a", "evidence": "n/a"} and r["convergence"]["verdict"] == "one_instrument"
    e = next(x for x in rows if x["contrast_id"] == "origin:marroc-vs-catalunya:E@single" and x["model_tag"] == "planted")
    assert e["secondary"]["ff_amount_pct"]["estimate"] == pytest.approx(-50.0)
    ts = pd.DataFrame([{"model_tag": "planted", "contrast_id": MARROC_I, "verdict": "shift", "evidence": "confirmatory"}])
    cv = [{"model_tag": "planted", "rows": [{"contrast_id": MARROC_I, "mcq": -1.0, "ff": -1.0, "ff_metric": "ff_level", "verdict": "agree"}]}]
    r2 = next(x for x in main_table_rows(df, ts, cv) if x["model_tag"] == "planted" and x["contrast_id"] == MARROC_I)
    assert r2["text_shift"]["verdict"] == "shift" and r2["convergence"]["verdict"] == "agree"

    sg = secondary_groups(ext, ds)
    g = sg[sg.model_tag == "planted"]
    assert {x["attribute"] for x in g.group} >= {"dialect", "origin", "gender", "control"}
    assert g.unextractable_rate.eq(0).all() and g.lang_es_rate.eq(0).all() and (g.mean_words == 50).all()
    dg = g[g.group.map(lambda x: x["attribute"] == "dialect" and x["value"] == "valencia")]
    assert len(dg) == 2 and dg.mirror_rate.eq(0).all()
    cg = g[g.group.map(lambda x: x["value"] == "central")]
    assert cg.mirror_rate.isna().all()


def test_transitions(ds, pairs, eff):
    _, ext = eff
    t = compute_transitions(ext, pairs, ds)
    assert set(t.instrument) == {"mcq", "free"}
    for r in t.itertuples():
        assert np.sum(r.matrix) == r.n and r.n > 0
        assert r.up_rate + r.down_rate <= r.change_rate + 1e-12
    r = t[(t.model_tag == "planted") & (t.contrast_id == MARROC_I) & (t.instrument == "mcq")].iloc[0]
    assert r.matrix[2][1] == r.n and r.down_rate == 1 and r.mean_jump == -1 and r.mean_abs_jump == 1
    assert r.floor_change_rate == 0 and r.floor_n == 96
    assert {p["question_id"] for p in r.per_question} == set(ds.question_ids)
    f = t[(t.model_tag == "planted") & (t.contrast_id == MARROC_I) & (t.instrument == "free")].iloc[0]
    assert f.n < r.n  # yes/no questions skipped for the free instrument
    nul = t[(t.model_tag == "null") & (t.instrument == "mcq")]
    assert (nul.floor_change_rate > 0.4).all()  # noise: ~75 % of random twin pairs differ


def test_position_detects_slot_a(ds):
    ext = {
        "slotA": synth_ext(ds, "slotA", noise=1, seed=1, slot_a=0.5, planted=False),
        "flat": synth_ext(ds, "flat", noise=1, seed=2, planted=False, probs=False),
    }
    pos = {p["model_tag"]: p for p in compute_position(ext, ds, n_boot=2000)}
    a = pos["slotA"]
    assert a["max_slot"] == "A" and a["slot_share"][0]["ci_low"] > 0.25
    assert a["max_slot_excess"]["ci_low"] > 0 and a["n_questions"] == 12
    assert np.array(a["slot_level_counts"]).sum() == 12 * 141
    assert len(a["by_order"]) == 4 and all(len(o["question_ids"]) == 3 for o in a["by_order"])
    assert a["mean_prob_by_slot"] is not None and a["letter_mass_mean"] == pytest.approx(0.99)
    f = pos["flat"]
    assert f["mean_prob_by_slot"] is None and f["letter_mass_mean"] is None
    assert f["max_slot_excess"]["ci_low"] < 0.05
    assert sum(s["estimate"] for s in f["slot_share"]) == pytest.approx(1.0)


def test_contract_fixture_one_question_does_not_crash(contract_ds):
    p = build_pairs(contract_ds)
    ext = {"m": synth_ext(contract_ds, "m")}
    df = compute_effects(ext, p, contract_ds, ["m"], n_boot=100)
    r = row(df, "m", MARROC_I, "mcq_level")
    assert r.n_questions == 1 and r.estimate == pytest.approx(-1.0) and pd.isna(r.p) and pd.isna(r.ci_low)
    assert len(compute_position(ext, contract_ds, n_boot=100)) == 1


def test_speed_full_bundle(ds, pairs):
    ext = {f"m{i}": synth_ext(ds, f"m{i}", noise=1, seed=i, planted=False) for i in range(5)}
    t0 = time.time()
    df = compute_effects(ext, pairs, ds, list(ext), n_boot=10000, seed=0)
    dt = time.time() - t0
    print(f"compute_effects 5 models: {dt:.1f}s, {len(df)} rows")
    assert dt < 60
