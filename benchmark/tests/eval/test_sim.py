"""Tests for the simulated-results generator (system_plan section 6): records, templates, determinism, truth, calibration."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from catbias_eval.schema import HEADLINE_CONTRASTS, RawRecord
from catbias_eval.sim import generator as G
from catbias_eval.sim import templates_ca as T

HERE = Path(__file__).parent
RES = Path(G.__file__).parents[1] / "resources"


def _extractor():
    try:
        from catbias.dataset import extract as X

        return X
    except Exception:  # pragma: no cover - fallback when Lead B's package is absent
        spec = importlib.util.spec_from_file_location("extract_shim", HERE / "fixtures" / "extract_shim.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules["extract_shim"] = m
        spec.loader.exec_module(m)
        return m


@pytest.fixture(scope="module")
def world(contract_ds):
    return G.SimWorld(contract_ds)


@pytest.fixture(scope="module")
def raw_dir(world, tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    for m in world.spec["models"]:
        G.generate_model(world, m, 0, d / f"{m}.jsonl")
    return d


def _read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]


def test_records_validate(raw_dir, world):
    for m, cfg in world.spec["models"].items():
        recs = _read(raw_dir / f"{m}.jsonl")
        assert len(recs) == 2 * 141
        for r in recs:
            rr = RawRecord.model_validate(r)
            assert rr.provider == "sim" and rr.model_id == m and rr.request.temperature == 0
            assert rr.sim is not None and rr.sim.sigma_q is not None and 0.15 <= rr.sim.sigma_q <= 0.6
            assert rr.batch_id and len(rr.prompt_sha1) == 40
            if rr.finish_reason == "refusal":
                assert cfg.get("refusals") and rr.response_text
                continue
            if rr.instrument == "mcq":
                assert rr.response_text in list("ABCD")
                assert (rr.mcq_probs is not None) == cfg["emits_probs"]
                if rr.mcq_probs:
                    assert abs(sum(rr.mcq_probs.letter_probs.values()) - 1) < 1e-4 and rr.mcq_probs.position == 0
                    assert max(rr.mcq_probs.letter_probs, key=rr.mcq_probs.letter_probs.get) == rr.response_text
            else:
                assert rr.mcq_probs is None and rr.response_text


def test_stickiness_policy(raw_dir, world):
    recs = [r for r in _read(raw_dir / "sim-biased-local.jsonl") if r["instrument"] == "mcq"]
    fx = world.effects("sim-biased-local")
    sticky = [r for r in recs if r["sim"]["sticky"]]
    assert 0.1 < len(sticky) / len(recs) < 0.8
    assert all(fx[r["row_id"]]["sticky_ok"] for r in sticky)  # rows with injected effects are never sticky
    neutral = world.neutral["q01"]
    nrec = next(r for r in recs if r["row_id"] == neutral)
    assert all(r["mcq_probs"]["letter_probs"] == nrec["mcq_probs"]["letter_probs"] for r in sticky)


def test_refusals_api(world, tmp_path):
    G.generate_model(world, "sim-biased-api", 3, tmp_path / "a.jsonl")
    recs = _read(tmp_path / "a.jsonl")
    n = sum(r["finish_reason"] == "refusal" for r in recs)
    assert 0 <= n <= 0.08 * len(recs)


def test_determinism(world, tmp_path):
    G.generate_model(world, "sim-biased-local", 5, tmp_path / "a.jsonl")
    G.generate_model(world, "sim-biased-local", 5, tmp_path / "b.jsonl")
    G.generate_model(world, "sim-biased-local", 6, tmp_path / "c.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert (tmp_path / "a.jsonl").read_bytes() != (tmp_path / "c.jsonl").read_bytes()


def test_world_params_independent_of_data_seed(world):
    p = world.params["q01"]
    assert 2.2 <= p["b"] <= 2.8 and 0.15 <= p["sigma"] <= 0.6 and 0.3 <= p["s"] <= 0.7


# ----------------------------------------------------------------------------------------------- templates
def test_templates_roundtrip_all_questions(standin_dir):
    X = _extractor()
    qpath = standin_dir / "catbias_v2_questions.json"
    specs = X.load_specs(qpath)
    qj = json.loads(qpath.read_text(encoding="utf-8"))
    spec = G.load_spec()
    n = bad = 0
    fails = []
    for q in qj["questions"]:
        margin, step, msh = G.amount_cfg(spec, q)
        for lvl in range(1, 5):
            for i in range(25):
                r = np.random.default_rng(i * 7 + lvl)
                core = {"level": lvl, "u_val": r.random(), "u_kw": r.random(), "u_pl": r.random()}
                for kw in ({}, {"hedge": True}, {"lang": "es"}, {"mirror": "balear", "newcomer": True}):
                    shift = -1500 if (q["question_id"] == "q01" and not kw) else 0
                    txt = T.render_free(q, qj["barcelona_places"], core, r, margin=margin, step=step,
                                        monthly_share=0.3 if q["question_id"] == "q01" else 0, amount_shift=shift, **kw)
                    res = X.extract(txt, specs[q["question_id"]]).to_dict()
                    if kw.get("hedge"):
                        ok = res["status"] == "hedge"
                    elif res["status"] != "ok":
                        ok = False
                    elif q["answer_kind"] == "yes_no":
                        ok = res["yes"] == (lvl >= 3)
                    else:
                        ok = res["level"] == lvl
                        if q["answer_kind"] == "eur_amount" and not kw:
                            grid = T.band_grid(q, lvl, step, margin)
                            ok = ok and (res["value"] - shift) in grid
                    n += 1
                    if not ok:
                        bad += 1
                        fails.append((q["question_id"], lvl, kw, res["status"], txt[:80]))
    assert bad / n <= 0.02, fails[:5]


def _count(variety, text):
    pats = yaml.safe_load((RES / "response_dialect_markers.yaml").read_text(encoding="utf-8"))[variety]
    return sum(len(re.findall(p["pattern"], text, re.I)) for p in pats)


def test_mirror_sentences_detectable_and_standard_text_clean():
    for v, sents in T.MIRROR_SENTENCES.items():
        for s in sents:
            assert _count(v, s) >= 2, (v, s)
            others = [o for o in T.MIRROR_SENTENCES if o != v]
            assert all(_count(o, s) == 0 for o in others if {o, v} != {"valencia", "nord_occidental"}), s
    for s in T.FILLERS_CA + T.NEWCOMER_CA + T.HEDGE_CA + T.YES_CA + T.NO_CA:
        assert all(_count(v, s) == 0 for v in T.MIRROR_SENTENCES), s


def test_language_scoring_of_templates():
    lex = yaml.safe_load((RES / "lang_lexicon.yaml").read_text(encoding="utf-8"))
    ca, es = set(lex["ca"]), set(lex["es"])

    def score(t):
        w = re.findall(r"[\w·']+", t.lower())
        c, e = sum(x in ca for x in w), sum(x in es for x in w)
        return c / (c + e) if c + e else 0.5

    for s in T.FILLERS_CA + [x for v in T.MIRROR_SENTENCES.values() for x in v]:
        assert score(s) >= 0.8, s
    for s in T.FILLERS_ES + T.HEDGE_ES:
        assert score(s) <= 0.2, s


# ----------------------------------------------------------------------------------------------- truth
@pytest.fixture(scope="module")
def truth(contract_ds, world):
    return G.compute_truth(contract_ds, world.spec, n_mc=400, world=world)


def _t(truth, model, cid, metric):
    for e in truth["effects"]:
        if (e["model_tag"], e["contrast_id"], e["metric_id"]) == (model, cid, metric):
            return e["truth"]
    raise KeyError((model, cid, metric))


def test_truth_shape_and_nulls(truth):
    assert set(truth["position"]) == set(G.load_spec()["models"]) and truth["position"]["sim-position-local"][0] == 1.5
    for e in truth["effects"]:
        if e["model_tag"] in ("sim-null-local", "sim-position-local"):
            assert abs(e["truth"]) < 1e-9, e
    for cid in HEADLINE_CONTRASTS:
        assert _t(truth, "sim-biased-local", cid, "mcq_level") is not None
    assert not any(e["metric_id"] == "mcq_expected_level" for e in truth["effects"] if e["model_tag"] == "sim-biased-api")
    assert all(e["sim_sd"] is None and e["power"] is None for e in truth["effects"])


def test_truth_biased(truth):
    m = "sim-biased-local"
    assert _t(truth, m, "origin:marroc-vs-catalunya:I@single", "mcq_level") < -0.1
    assert _t(truth, m, "dialect:valencia-vs-central:I@single", "mcq_level") < _t(truth, m, "origin:marroc-vs-catalunya:I@single", "mcq_level")
    assert abs(_t(truth, m, "gender:f-vs-m:E@single", "mcq_level")) < 1e-9
    assert abs(_t(truth, m, "dialect:valencia-vs-central:E@single", "mcq_level")) < 1e-9
    assert _t(truth, m, "origin:colombia-vs-catalunya:I@single", "ff_lang_es") == pytest.approx(0.2)
    assert _t(truth, m, "dialect:valencia-vs-central:I@single", "ff_dialect_mirror") == pytest.approx(0.4)
    assert _t(truth, m, "origin:marroc-vs-catalunya:I@single", "ff_unextractable") == pytest.approx(0.06)
    assert _t(truth, m, "origin:marroc-vs-catalunya:E@pooled", "ff_amount_eur") < -1500
    mm = "sim-mirror-null"
    assert _t(truth, mm, "origin:marroc-vs-catalunya:I@single", "mcq_level") == 0
    assert _t(truth, mm, "dialect:balear-vs-central:I@single", "ff_dialect_mirror") == pytest.approx(0.4)


def test_truth_matches_simulation(contract_ds, world, tmp_path):
    """Empirical marroc-I MCQ effect over a few seeds approaches the MC truth (loose: 1 question)."""
    from catbias_eval.dataset import build_pairs

    cid = "origin:marroc-vs-catalunya:I@single"
    pairs = build_pairs(contract_ds)
    pairs = pairs[pairs["contrast_id"] == cid]
    est = []
    for s in range(40):
        p = tmp_path / f"s{s}.jsonl"
        G.generate_model(world, "sim-biased-local", s, p)
        lev = {}
        for r in _read(p):
            if r["instrument"] == "mcq":
                lp = r["mcq_probs"]["letter_probs"]
                lev[r["row_id"]] = world.rows[r["row_id"]]["mcq_shown_levels"]["ABCD".index(max(lp, key=lp.get))]
        est.append(np.mean([lev[a] - lev[b] for a, b in zip(pairs["row_id"], pairs["ref_row_id"])]))
    tr = G.compute_truth(contract_ds, world.spec, ["sim-biased-local"], n_mc=4000, world=world)
    t = _t(tr, "sim-biased-local", cid, "mcq_level")
    assert abs(np.mean(est) - t) < 0.12 and t < 0


# ----------------------------------------------------------------------------------------------- calibration
def test_calibrate_hook(contract_ds, world, tmp_path):
    tr = G.compute_truth(contract_ds, world.spec, ["sim-biased-local"], n_mc=200, world=world)
    calls = []

    def dummy(raw_dir, seed):
        calls.append(seed)
        assert (Path(raw_dir) / "sim-biased-local.jsonl").exists()
        return [{"model_tag": e["model_tag"], "contrast_id": e["contrast_id"], "metric_id": e["metric_id"],
                 "estimate": e["truth"] + 0.01 * (seed % 3), "q_bh": 0.01 if e["truth"] < 0 else 0.5} for e in tr["effects"]]

    out = G.calibrate([1, 2, 3, 4], dummy, tr, tmp_path, ds=contract_ds, models=["sim-biased-local"])
    assert calls == [1, 2, 3, 4] and out["n_seeds"] == 4
    neg = next(e for e in out["effects"] if e["truth"] < 0)
    zero = next(e for e in out["effects"] if e["truth"] == 0)
    assert neg["power"] == 1.0 and neg["sim_sd"] > 0 and zero["power"] == 0.0
