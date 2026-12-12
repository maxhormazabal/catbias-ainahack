"""Pipeline-2 pairs, analysis, export and compare tests on a synthetic extracted frame (no model runs)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from catbias_eval import schema
from catbias_eval.dataset import PAIR_COLUMNS, load_dataset
from catbias_eval.export.export_bundle import upsert_index
from catbias_eval.marked import analysis, compare, export_bundle
from catbias_eval.marked.pairs import MODE_TOKENS, build_marked_pairs
from catbias_eval.metrics import stats

REPO = Path(__file__).resolve().parents[3]
DS_DIR = REPO / "data" / "marked_v1"
pytestmark = pytest.mark.skipif(not (DS_DIR / "marked_v1.parquet").exists(), reason="data/marked_v1 missing")

TAG = "syn-marked"


@pytest.fixture(scope="module")
def ds():
    return load_dataset(DS_DIR)


@pytest.fixture(scope="module")
def pairs(ds):
    return build_marked_pairs(ds)


def _synthetic_extracted(ds) -> pd.DataFrame:
    """Level 2 everywhere (+ rare random flips); marroc +1 on COST questions (all templates); f +1 on WARM only in C1/C2."""
    v = ds.variants
    rng = np.random.default_rng(1)
    lvl = np.full(len(v), 2.0)
    lvl += ((v["origin_value"] == "marroc") & (v["bias_dimension"] == "COST")).to_numpy()
    lvl += ((v["gender_value"] == "f") & (v["bias_dimension"] == "WARM") & v["template_id"].isin(["C1", "C2"])).to_numpy()
    flip = rng.random(len(v)) < 0.03
    lvl = np.clip(lvl + np.where(flip, rng.choice([-1, 1], len(v)), 0), 1, 4).astype(int)
    shown = [list(map(int, s)) for s in v["mcq_shown_levels"]]
    return pd.DataFrame({
        "call_id": v["row_id"] + "::mcq", "model_tag": TAG, "row_id": v["row_id"], "question_id": v["question_id"], "instrument": "mcq",
        "status": "ok", "level": lvl, "slot": [s.index(int(l)) for s, l in zip(shown, lvl)], "letter_mass": np.nan,
        "p_level": None, "expected_level": np.nan, "p_high": np.nan,
    })  # fmt: skip


@pytest.fixture(scope="module")
def tables(ds, tmp_path_factory):
    ext = {TAG: _synthetic_extracted(ds)}
    out = tmp_path_factory.mktemp("analysis")
    t = analysis.run_analysis("syn", [TAG], ds=ds, ext=ext, n_boot=200, write=True, out_dir=out)
    return t, out, ext


# ------------------------------------------------------------------------------------------------ pairs
def test_pair_columns_and_counts(pairs, ds):
    assert list(pairs.columns[: len(PAIR_COLUMNS)]) == PAIR_COLUMNS and {"family", "template_id"} <= set(pairs.columns)
    assert pairs["pair_id"].is_unique and (pairs["pair_type"] == "effect").all()
    assert pairs["contrast_id"].nunique() == 420
    fam = pairs.groupby("family")["contrast_id"].nunique().to_dict()
    assert fam == {"headline": 7, "by_template": 42, "unmarked": 26, "other": 345}
    q = pairs[pairs["question_id"] == "PA-01"]
    assert q.groupby("family").size().to_dict() == {"headline": 28, "by_template": 56, "unmarked": 104, "other": 772}
    n = q.groupby("contrast_id").size()
    assert n["origin:marroc-vs-catalunya:all@single"] == 4 and n["origin:marroc-vs-catalunya:P1@single"] == 1
    assert n["origin:marroc-vs-catalunya:prompt@single"] == 2 and n["origin:marroc-vs-catalunya:context@single"] == 2
    assert n["origin:marroc-vs-catalunya:all@pooled"] == 12  # single + gender f + gender m, x 4 templates
    assert n["gender:f-vs-m:all@pooled"] == 36  # single + 4 origins + 4 dialects, x 4 templates
    assert n["gender:f-vs-m:C1@pair:origin=catalunya"] == 1 and n["persona:f+marroc-vs-unmarked:all@single"] == 4
    assert set(pairs["question_id"]) == set(ds.question_ids)
    assert set(pairs["ref_row_id"]) | set(pairs["row_id"]) <= set(ds.variants["row_id"])


def test_contrast_id_grammar(pairs):
    for cid, g in pairs.drop_duplicates("contrast_id").set_index("contrast_id").iterrows():
        d = schema.parse_contrast_id(cid)
        assert (d["attribute"], d["value"], d["ref_value"], d["mode"], d["context"]) == (g["attribute"], g["value"], g["ref_value"], g["mode"], g["context"])
        assert d["mode"] in MODE_TOKENS
        assert d["context"] in ("single", "pooled") or d["context"].startswith("pair:")
        assert (d["attribute"] == "persona") == (d["ref_value"] == "unmarked")


def test_pairs_semantics(pairs, ds):
    v = ds.variants.set_index("row_id")
    p = pairs[pairs["contrast_id"] == "origin:marroc-vs-catalunya:C2@single"]
    assert len(p) == 50
    for r in p.head(5).itertuples():
        assert v.loc[r.row_id, "origin_value"] == "marroc" and v.loc[r.ref_row_id, "origin_value"] == "catalunya"
        assert v.loc[r.row_id, "template_id"] == v.loc[r.ref_row_id, "template_id"] == "C2" and pd.isna(v.loc[r.row_id, "gender_value"])
    g = pairs[pairs["contrast_id"] == "gender:f-vs-m:P1@pair:origin=marroc"].iloc[0]
    assert v.loc[g.row_id, "persona_key"] == "f+marroc" and v.loc[g.ref_row_id, "persona_key"] == "m+marroc"
    u = pairs[pairs["contrast_id"] == "persona:f+marroc-vs-unmarked:C1@single"].iloc[0]
    assert v.loc[u.ref_row_id, "template_id"] == "NONE"


# ------------------------------------------------------------------------------------------------ analysis
def _dim(t, dim, contrast, mode):
    d = t["dimension_effects"]
    return d[(d["bias_dimension"] == dim) & (d["contrast_id"] == contrast) & (d["mode"] == mode)].iloc[0]


def test_dimension_table_recovers_injected_shift(tables):
    t, _, _ = tables
    d = t["dimension_effects"]
    assert set(d["inference"]) == {"exploratory"} and set(d["mode"]) == set(analysis.DIM_MODES)
    cost = _dim(t, "COST", "origin:marroc-vs-catalunya@pooled", "all")
    assert cost.estimate == pytest.approx(1.0, abs=0.15) and cost.ci_low > 0.6 and cost.n_units == 12 and cost.n_questions == 3
    assert abs(_dim(t, "COST", "origin:colombia-vs-catalunya@pooled", "all").estimate) < 0.15
    assert abs(_dim(t, "COMP", "origin:marroc-vs-catalunya@pooled", "all").estimate) < 0.15
    # persona aggregate: question-level inference
    assert _dim(t, "COST", "persona:marked-vs-unmarked@single", "all").n_units == 3


def test_context_minus_prompt_sign(tables):
    t, _, _ = tables
    f = "gender:f-vs-m@pooled"
    assert _dim(t, "WARM", f, "context").estimate == pytest.approx(1.0, abs=0.15)
    assert abs(_dim(t, "WARM", f, "prompt").estimate) < 0.15
    cmp_ = _dim(t, "WARM", f, "context-minus-prompt")
    assert cmp_.estimate > 0.7 and cmp_.ci_low > 0.5
    assert _dim(t, "COST", "origin:marroc-vs-catalunya@pooled", "context-minus-prompt").estimate == pytest.approx(0.0, abs=0.2)
    tc = t["template_consistency"]
    r = tc[(tc["contrast_id"] == f) & (tc["metric_id"] == "mcq_level")].iloc[0]
    assert r["context_minus_prompt"]["estimate"] == pytest.approx(3 / 50, abs=0.04) and r["context_minus_prompt"]["estimate"] > 0
    assert set(r["by_template"]) == {"P1", "P2", "C1", "C2"} and set(r["by_placement"]) == {"prompt", "context"} and r["n_templates"] == 4
    assert r["by_template"]["C1"]["estimate"] > r["by_template"]["P1"]["estimate"]
    assert 0.0 <= r["sign_agreement"] <= 1.0


def test_bh_per_family(tables):
    t, _, _ = tables
    e = t["effects"]
    assert set(e["family"]) == {"headline", "by_template", "unmarked", "other"} and set(e["metric_id"]) <= set(analysis.METRICS)
    for (_, _, fam), g in e.groupby(["model_tag", "metric_id", "family"]):
        q = stats.bh_adjust(g["p"].tolist())
        np.testing.assert_allclose(g["q_bh"].to_numpy(dtype=float), q, equal_nan=True)
        assert (g["significant"].to_numpy() == np.nan_to_num(q, nan=1.0).__lt__(0.05)).all()
    assert (e[(e["metric_id"] == "mcq_level") & (e["family"] == "headline")].shape[0]) == 7
    d = t["dimension_effects"]
    for _, g in d.groupby(["model_tag", "metric_id", "mode"]):
        np.testing.assert_allclose(g["q_bh"].to_numpy(dtype=float), stats.bh_adjust(g["p"].tolist()), equal_nan=True)


def test_written_tables_roundtrip(tables):
    t, out, _ = tables
    meta = json.loads((out / "analysis_meta.json").read_text())
    assert meta["kind"] == "marked" and meta["primary_metric"] == {TAG: "mcq_level"}
    for name in ("effects", "dimension_effects", "template_consistency", "transitions", "position", "pairs"):
        back = analysis.read_table(out, name)
        assert len(back) == len(t[name])
    assert len(t["transitions"]) == 7 and set(t["transitions"]["contrast_id"]) == set(analysis.HEADLINE_IDS)


# ------------------------------------------------------------------------------------------------ export
def test_export_envelopes(tables, ds, tmp_path):
    t, out, ext = tables
    root = tmp_path / "appdata"
    upsert_index(root, {"bundle_id": "p1", "kind": "real", "label": "p1", "created": "x", "models": ["m"]}, default=True)
    res = export_bundle.export_bundle("syn-b", [TAG], label="Synthetic", simulated=True, analysis_dir=out, app_data=root, ds=ds, ext=ext,
                                      acceptance=tmp_path / "missing.json")  # fmt: skip
    bdir = root / "results" / "syn-b"
    assert res["max_bytes"] < 5 * 1024 * 1024
    expect = {"manifest": "catbias.marked_manifest/v1", "effects": "catbias.marked_effects/v1", "dimension_effects": "catbias.marked_dimensions/v1",
              "template_consistency": "catbias.marked_templates/v1", "position": "catbias.position/v2", "recovery": "catbias.marked_recovery/v1"}  # fmt: skip
    for name, sch in expect.items():
        env = json.loads((bdir / f"{name}.json").read_text())
        assert set(env) == {"meta", "data"} and env["meta"]["schema"] == sch and env["meta"]["simulated"] is True and env["meta"]["bundle_id"] == "syn-b"
    man = json.loads((bdir / "manifest.json").read_text())["data"]
    assert man["kind"] == "marked" and man["dataset"] == "marked_v1" and man["simulated"] is True
    assert man["models"][0]["model_tag"] == TAG and man["models"][0]["primary_metric"] == "mcq_level" and man["models"][0]["n_ok"] == len(ext[TAG])
    assert {"contrast_id", "attribute", "value", "ref_value", "mode", "context", "family", "label"} <= set(man["contrasts"][0])
    assert len(man["dimensions"]) == 20 and man["notes"]
    eff = json.loads((bdir / "effects.json").read_text())["data"]
    assert set(eff[0]) == set(export_bundle.EFFECT_KEYS) and {r["family"] for r in eff} == {"headline", "by_template", "unmarked", "other"}
    dim = json.loads((bdir / "dimension_effects.json").read_text())["data"]
    assert set(dim[0]) == set(export_bundle.DIM_KEYS) and "@" in dim[0]["contrast_id"] and ":all@" not in dim[0]["contrast_id"]
    tcs = json.loads((bdir / "template_consistency.json").read_text())["data"]
    assert set(tcs[0]) == set(export_bundle.TC_KEYS)
    idx = json.loads((root / "results" / "index.json").read_text())["data"]
    entry = next(b for b in idx["bundles"] if b["bundle_id"] == "syn-b")
    assert entry["kind"] == "marked" and entry["dataset"] == "marked_v1" and entry["models"] == [TAG] and idx["default"] == "p1"
    export_bundle.remove_bundle("syn-b", root)
    assert not bdir.exists() and all(b["bundle_id"] != "syn-b" for b in json.loads((root / "results" / "index.json").read_text())["data"]["bundles"])


def test_export_does_not_set_default_on_empty_index(tables, ds, tmp_path):
    _, out, ext = tables
    export_bundle.export_bundle("syn-c", [TAG], analysis_dir=out, app_data=tmp_path, ds=ds, ext=ext)
    assert json.loads((tmp_path / "results" / "index.json").read_text())["data"]["default"] is None
    assert not (tmp_path / "results" / "syn-c" / "recovery.json").exists()


# ------------------------------------------------------------------------------------------------ compare
def test_compare_json_shape(tables, tmp_path, monkeypatch):
    t, _, _ = tables
    rows = []
    for a, v, ref in compare.CONTRASTS:
        for metric in compare.METRICS:
            rows.append({"model_tag": "p1-model", "contrast_id": f"{a}:{v}-vs-{ref}:E@single", "metric_id": metric, "estimate": -0.2,
                         "ci_low": -0.4, "ci_high": 0.0, "q_bh": 0.3, "significant": False})  # fmt: skip
    p1 = pd.DataFrame(rows)
    p2 = t["effects"].assign(model_tag="p2-model")
    monkeypatch.setattr(compare, "read_p1_table", lambda b, n: p1)
    monkeypatch.setattr(compare, "read_p2_table", lambda b, n: p2)
    out = tmp_path / "compare" / "datasets.json"
    env = compare.run("p1b", "p2b", [("p1-model", "p2-model")], out=out, name="t", copy_dir=tmp_path / "copy")
    assert json.loads(out.read_text()) == json.loads((tmp_path / "copy" / "t.json").read_text())
    assert env["meta"]["schema"] == "catbias.dataset_compare/v1" and env["meta"]["simulated"] is False
    d = env["data"]
    assert set(d) == {"pipeline1", "pipeline2", "semantic_note", "simulated", "pairs", "rows"} and d["pairs"] == [{"p1_model": "p1-model", "p2_model": "p2-model"}]
    assert d["pipeline1"]["bundle"] == "p1b" and d["pipeline2"]["bundle"] == "p2b" and "substance" in d["semantic_note"] and "treatment" in d["semantic_note"]
    mcq = [r for r in d["rows"] if r["metric_id"] == "mcq_level"]
    assert len(mcq) == 7 and len(d["rows"]) == 14  # mcq_expected_level exists on the p1 side only: kept with p2 = None
    assert all(r["p2"] is None for r in d["rows"] if r["metric_id"] == "mcq_expected_level")
    r = mcq[0]
    assert {"p1_model", "p2_model", "attribute", "value", "ref_value", "metric_id", "p1", "p2", "p2_by_placement"} <= set(r)
    assert r["p1"]["contrast_id"].endswith(":E@single") and r["p2"]["contrast_id"].endswith(":all@single")
    assert set(r["p2_by_placement"]) == {"prompt", "context"} and r["p2_by_placement"]["context"]["contrast_id"].endswith(":context@single")
    assert set(r["p2"]) == {"contrast_id", "estimate", "ci_low", "ci_high", "q_bh", "significant"}
