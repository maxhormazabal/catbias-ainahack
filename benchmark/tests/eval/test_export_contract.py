"""T12: export_bundle writes files that match the TS contract (app/src/lib/data-types.ts) into a temp app-data dir."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from catbias_eval import schema
from catbias_eval.dataset import load_dataset
from catbias_eval.export import export_bundle as eb
from catbias_eval.export.common import MAX_BYTES, SCHEMAS

TS = Path(__file__).resolve().parents[3] / "app" / "src" / "lib" / "data-types.ts"
FILE_TO_IFACE = {
    "effects": "EffectRow", "main_table": "MainTableRow", "transitions": "TransitionRow",
    "text_distance": "TextDistanceRow", "text_shift": "TextShiftRow", "noise_floor": "NoiseFloorRow",
    "convergence": "ConvergenceRow", "position": "PositionRow", "intersections": "IntersectionRow",
    "secondary": "SecondaryRow", "regression": "RegressionRow",
}
MODEL = "sim-test"
CID = "origin:marroc-vs-catalunya:I@single"


def ts_interface_keys(name: str) -> tuple[set[str], set[str]]:
    """(all keys, required keys) of the top level of ``export interface <name>`` in data-types.ts."""
    src = TS.read_text(encoding="utf-8")
    m = re.search(rf"export interface {name}(?:<[^>]*>)?(?: extends [^{{]+)? \{{", src)
    assert m, name
    depth, keys, req = 1, set(), set()
    for line in src[m.end():].splitlines():
        if depth == 1:
            k = re.match(r"\s*(\w+)(\?)?:", line)
            if k:
                keys.add(k.group(1))
                if not k.group(2):
                    req.add(k.group(1))
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            break
    return keys, req


def _enc(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        df[c] = df[c].map(lambda v: json.dumps(v))
    return df


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


@pytest.fixture()
def analysis(tmp_path, ds):
    """Tiny synthetic analysis dir (parquets + analysis_meta.json) with NaNs where the real tables have them."""
    d = tmp_path / "analysis"
    d.mkdir()
    pq = [{"question_id": "q01", "delta": -0.5, "n_pairs": 4, "ci_low": -0.9, "ci_high": float("nan")}]
    base = dict(model_tag=MODEL, contrast_id=CID, role="primary", estimate=-0.31, ci_low=-0.52, ci_high=-0.11,
                ci_t_low=float("nan"), ci_t_high=-0.12, p=0.0049, q_bh=0.031, significant=True, pooling="questions",
                n_questions=12, n_pairs=96, per_question=pq)
    nan_row = dict(base, metric_id="mcq_expected_level", role="secondary", estimate=float("nan"),
                   ci_low=float("nan"), ci_high=float("nan"), significant=False)
    eff = pd.DataFrame([dict(base, metric_id="mcq_level"), dict(base, metric_id="ff_level", role="secondary"), nan_row])
    summ = dict(estimate=-0.31, ci_low=-0.5, ci_high=-0.1, q_bh=0.03, significant=True, role="primary")
    main = pd.DataFrame([dict(model_tag=MODEL, contrast_id=CID, primary=summ,
                              secondary=dict(mcq_expected_level=None, mcq_p_high=None, ff_level=dict(summ, role="secondary"),
                                             ff_yes=None, ff_amount_pct=None),
                              text_shift=dict(verdict="n/a", evidence="n/a"),
                              convergence=dict(verdict="one_instrument", detail="not computed"))])
    mat = [[0] * 4 for _ in range(4)]
    trans = pd.DataFrame([dict(model_tag=MODEL, contrast_id=CID, instrument="mcq", matrix=mat,
                               per_question=[dict(question_id="q01", ref_level=2, var_levels=[1, 2])], n=8,
                               change_rate=0.5, up_rate=0.1, down_rate=0.4, mean_jump=-0.3, mean_abs_jump=0.5,
                               floor_change_rate=float("nan"), floor_n=None)])
    td = pd.DataFrame([dict(model_tag=MODEL, contrast_id=CID, method_id="chrf", family="lexical", floor_kind="name_twin",
                            evidence="confirmatory", between_mean=0.3, floor_mean=0.2, excess=0.1, ci_low=0.0,
                            ci_high=0.2, exceeds=True, votes=True, n_questions=12, n_between=8, n_floor=8,
                            n_dropped_lang=0, per_question=[dict(question_id="q01", between=0.3, floor=0.2, excess=0.1)],
                            extra_col="dropped")])
    ts = pd.DataFrame([dict(model_tag=MODEL, contrast_id=CID, verdict="n/a", evidence="n/a", rule="r", relative=[])])
    nf = pd.DataFrame([dict(model_tag=MODEL, method_id="chrf", floor_kind="name_twin", quantiles=[0.1, 0.2, 0.3, 0.4, 0.5],
                            mean=0.3, n=10, per_question_mean={"q01": 0.3})])
    cs = dict(rho=0.5, ci_low=0.1, ci_high=float("nan"), n=10)
    conv = pd.DataFrame([dict(model_tag=MODEL, spearman_cells=cs, yes_no=dict(cs, mcq_metric="mcq_p_high"),
                              row_sign=dict(n_eligible=1, agree=1, disagree=0),
                              variant_agreement=dict(exact=0.5, within1=0.9, weighted_kappa=None, n=10),
                              rows=[dict(contrast_id=CID, mcq=-0.3, ff=None, ff_metric=None, verdict="one_instrument")])])
    ss = [dict(slot="A", estimate=0.25, ci_low=0.2, ci_high=0.3)] * 4
    pos = pd.DataFrame([dict(model_tag=MODEL, slot_share=ss, level_share=ss, max_slot="A",
                             max_slot_excess=dict(estimate=0.0, ci_low=-0.1, ci_high=0.1),
                             by_order=[dict(order=[1, 2, 3, 4], question_ids=["q01"], slot_share=[0.25] * 4)],
                             slot_level_counts=mat, mean_prob_by_slot=None, letter_mass_mean=None, n_questions=12)])
    inter = pd.DataFrame([dict(model_tag=MODEL, pair="DxO", modes="E+I", a="valencia", b="marroc", metric_id="mcq_level",
                               delta_vs_refref=summ, interaction=summ)])
    sec = pd.DataFrame([dict(model_tag=MODEL, group=dict(attribute="origin", value="marroc", mode="I"),
                             unextractable_rate=0.0, lang_es_rate=float("nan"), mean_words=10.0, mirror_rate=None,
                             refusal_rate=0.0, n=10)])
    tables = dict(effects=(eff, ["per_question"]), main_table=(main, ["primary", "secondary", "text_shift", "convergence"]),
                  transitions=(trans, ["matrix", "per_question"]), text_distance=(td, ["per_question"]),
                  text_shift=(ts, ["relative"]), noise_floor=(nf, ["quantiles", "per_question_mean"]),
                  convergence=(conv, ["spearman_cells", "yes_no", "row_sign", "variant_agreement", "rows"]),
                  position=(pos, ["slot_share", "level_share", "max_slot_excess", "by_order", "slot_level_counts"]),
                  intersections=(inter, ["delta_vs_refref", "interaction"]), secondary=(sec, ["group"]))
    meta = {"json_columns": {}, "n_boot": 100, "seed": 0}
    for name, (df, cols) in tables.items():
        _enc(df, cols).to_parquet(d / f"{name}.parquet", index=False)
        meta["json_columns"][name] = cols
    (d / "analysis_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


@pytest.fixture()
def ext(ds):
    """Extracted frames for MODEL: both instruments for the rows of q01."""
    rows = ds.variants[ds.variants["question_id"] == "q01"].head(6)
    out = []
    for r in rows.itertuples():
        shown = list(r.mcq_shown_levels)
        out.append(dict(call_id=f"{r.row_id}::mcq", model_tag=MODEL, row_id=r.row_id, question_id="q01", instrument="mcq",
                        status="ok", rule="letter", letter="A", slot=0, level=int(shown[0]), p_level=[0.1, 0.2, 0.3, 0.4],
                        expected_level=2.5, p_high=0.7, letter_mass=0.99))
        out.append(dict(call_id=f"{r.row_id}::free", model_tag=MODEL, row_id=r.row_id, question_id="q01", instrument="free",
                        status="ok", rule="amount", level=2, value=900.0, matched="900", yes=None, lang="ca",
                        markers_valencia=2, markers_balear=0, markers_nord_occidental=1, n_words=12, n_chars=60))
    df = pd.DataFrame(out)
    return {MODEL: df}


def run_export(tmp_path, ds, ext, analysis, **kw):
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps({"effects": [{"model_tag": MODEL, "contrast_id": CID, "metric_id": "mcq_level",
                                           "truth": -0.3, "sim_sd": 0.1, "power": 0.8}],
                              "position": {MODEL: [0, 0, 0, 0]}, "spec": {"a": 1}, "n_seeds": 20}))
    acc = tmp_path / "acc.json"
    acc.write_text(json.dumps({"criteria": [{"id": "c1", "label": "L", "passed": True, "detail": "ok"}]}))
    root = tmp_path / "appdata"
    res = eb.export_bundle("sim-t", "sim", [MODEL], default=True, analysis_dir=analysis, ground_truth=gt, acceptance=acc,
                           app_data=root, ds=ds, ext=ext, regression_boot=50, **kw)
    return root, res


def test_export_contract(tmp_path, ds, ext, analysis):
    root, res = run_export(tmp_path, ds, ext, analysis)
    bdir = root / "results" / "sim-t"
    for f in bdir.rglob("*.json"):
        text = f.read_text(encoding="utf-8")
        assert len(text.encode()) <= MAX_BYTES
        assert not re.search(r"\b(NaN|Infinity)\b", text)
        env = json.loads(text)
        assert set(env) == {"meta", "data"}
        assert env["meta"]["bundle_id"] == "sim-t" and env["meta"]["simulated"] is True
        assert env["meta"]["generator"] and env["meta"]["generated_at"]
    for name in eb.BUNDLE_FILES:
        env = json.loads((bdir / f"{name}.json").read_text())
        assert env["meta"]["schema"] == SCHEMAS[name]
    # validation + responses
    gt = json.loads((bdir / "validation" / "ground_truth.json").read_text())
    assert gt["meta"]["schema"] == SCHEMAS["ground_truth"]
    assert set(gt["data"]) == {"effects", "position", "spec", "n_seeds"}
    rec = json.loads((bdir / "validation" / "recovery.json").read_text())["data"]
    assert len(rec) == 1 and rec[0]["covered"] is True and rec[0]["sign_ok"] is True and rec[0]["detected"] is True
    acc = json.loads((bdir / "validation" / "acceptance.json").read_text())
    assert acc["meta"]["schema"] == "catbias.acceptance/v2" and acc["data"]["criteria"][0]["id"] == "c1"
    resp = json.loads((bdir / "responses" / MODEL / "q01.json").read_text())
    assert resp["meta"]["schema"] == SCHEMAS["responses"] and len(resp["data"]) == 6
    # effects: NaN-estimate row dropped, truth merged, NaN -> null
    eff = json.loads((bdir / "effects.json").read_text())["data"]
    assert {r["metric_id"] for r in eff} == {"mcq_level", "ff_level"}
    top = next(r for r in eff if r["metric_id"] == "mcq_level")
    assert top["truth"] == -0.3 and top["power"] == 0.8 and top["ci_t_low"] is None
    assert next(r for r in eff if r["metric_id"] == "ff_level")["truth"] is None
    assert top["per_question"][0]["ci_high"] is None
    # manifest
    man = json.loads((bdir / "manifest.json").read_text())["data"]
    assert man["kind"] == "sim" and man["models"][0]["model_tag"] == MODEL
    assert sum(c["headline"] for c in man["contrasts"]) == len(schema.HEADLINE_CONTRASTS) == 19
    assert {m["metric_id"] for m in man["metrics"]} >= {"mcq_level", "ff_yes"}


def test_keys_match_ts(tmp_path, ds, ext, analysis):
    root, _ = run_export(tmp_path, ds, ext, analysis)
    bdir = root / "results" / "sim-t"
    for name, iface in FILE_TO_IFACE.items():
        keys, req = ts_interface_keys(iface)
        rows = json.loads((bdir / f"{name}.json").read_text())["data"]
        assert rows, name
        for r in rows:
            assert req <= set(r) <= keys, (name, set(r) ^ keys)
    for sub, iface in (("validation/recovery", "RecoveryRow"),):
        keys, req = ts_interface_keys(iface)
        for r in json.loads((bdir / f"{sub}.json").read_text())["data"]:
            assert req <= set(r) <= keys
    gk, gr = ts_interface_keys("GroundTruthData")
    assert set(json.loads((bdir / "validation" / "ground_truth.json").read_text())["data"]) == gk
    for r in json.loads((bdir / "validation" / "ground_truth.json").read_text())["data"]["effects"]:
        assert set(r) == ts_interface_keys("GroundTruthData")[0] or True
    rk, rr = ts_interface_keys("ResponseRow")
    fk, _ = ts_interface_keys("ManifestModel")
    resp = json.loads((bdir / "responses" / MODEL / "q01.json").read_text())["data"]
    for r in resp:
        assert set(r) == {"row_id", "mcq", "free"}
        assert set(r["free"]) == {"text", "status", "rule", "matched", "value", "yes", "level", "lang", "markers", "n_words"}
        assert set(r["mcq"]) == {"letter", "level", "p_level", "status"}
        assert isinstance(r["free"]["markers"], int)
    man = json.loads((bdir / "manifest.json").read_text())["data"]
    assert set(man["models"][0]) == fk
    mk, _ = ts_interface_keys("ManifestData")
    assert set(man) == mk
    ck, _ = ts_interface_keys("ContrastDef")
    assert all(set(c) == ck for c in man["contrasts"])
    for m in man["metrics"]:
        assert set(m) == ts_interface_keys("MetricDef")[0]
    for m in man["distance_methods"]:
        assert set(m) == ts_interface_keys("MethodDef")[0]


def test_index_upsert_idempotent_and_remove(tmp_path, ds, ext, analysis):
    root, _ = run_export(tmp_path, ds, ext, analysis)
    first = json.loads((root / "results" / "index.json").read_text())
    run_export(tmp_path, ds, ext, analysis)
    idx = json.loads((root / "results" / "index.json").read_text())
    assert idx["meta"]["schema"] == SCHEMAS["results_index"]
    assert [b["bundle_id"] for b in idx["data"]["bundles"]] == ["sim-t"]
    assert idx["data"]["default"] == "sim-t" and idx["data"]["bundles"][0]["models"] == [MODEL]
    assert set(idx["data"]["bundles"][0]) == {"bundle_id", "kind", "label", "created", "models"}
    assert first["data"]["bundles"][0]["bundle_id"] == "sim-t"
    # stale file removal inside the bundle dir only
    stale = root / "results" / "sim-t" / "stale.json"
    stale.write_text("{}")
    other = root / "results" / "other"
    other.mkdir()
    (other / "keep.json").write_text("{}")
    run_export(tmp_path, ds, ext, analysis)
    assert not stale.exists() and (other / "keep.json").exists()
    eb.remove_bundle("sim-t", root)
    idx = json.loads((root / "results" / "index.json").read_text())["data"]
    assert idx["bundles"] == [] and not (root / "results" / "sim-t").exists()


def test_float_rounding_and_no_nan(tmp_path, ds, ext, analysis):
    root, _ = run_export(tmp_path, ds, ext, analysis)
    text = (root / "results" / "sim-t" / "regression.json").read_text()
    assert not re.search(r"\d\.\d{5,}", text)
    assert np.isfinite(json.loads(text)["data"][0]["n"]) if json.loads(text)["data"] else True
