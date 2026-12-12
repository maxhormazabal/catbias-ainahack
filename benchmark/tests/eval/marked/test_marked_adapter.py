"""Pipeline-2 dataset adapter tests (build into tmp_path from benchmark/)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from catbias_eval.dataset import CELL_COLUMNS, VARIANT_COLUMNS, load_dataset
from catbias_eval.marked import adapter, export_dataset

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "prompt_sets" / "benchmark"
pytestmark = pytest.mark.skipif(not (SRC / "prompts.jsonl").exists(), reason="benchmark/ missing")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("marked_v1")
    manifest = adapter.build(SRC, out)
    return out, manifest


@pytest.fixture(scope="module")
def ds(built):
    return load_dataset(built[0])


def test_validation_and_counts(built, ds):
    _, m = built
    assert m["validation"]["passed"], [c for c in m["validation"]["checks"] if not c["passed"]]
    assert m["file_stem"] == "marked_v1" and m["instruments"] == ["mcq"] and m["run_namespace"] == "marked"
    assert len(ds.variants) == 5250 and len(ds.cells) == 10450
    assert (ds.cells.groupby("question_id").size() == 209).all()
    assert (ds.variants.groupby("question_id").size() == 105).all()
    assert ds.cells["attribute_set"].value_counts().to_dict() == {"U": 104 * 50, "OxG": 32 * 50, "DxG": 32 * 50, "O": 16 * 50, "D": 16 * 50, "G": 8 * 50, "control": 50}


def test_load_dataset_columns(ds):
    assert set(VARIANT_COLUMNS) <= set(ds.variants.columns)
    assert set(CELL_COLUMNS) <= set(ds.cells.columns)
    assert (ds.variants["row_idx"].values == range(len(ds.variants))).all()
    assert ds.manifest["dataset_kind"] == "marked"


def test_refs_exist(ds):
    known = set(ds.variants["row_id"])
    for col in ("row_id", "ref_row_id", "ref_a1_row_id", "ref_a2_row_id"):
        assert set(ds.cells[col].dropna()) <= known
    assert set(ds.variants["ref_row_id"].dropna()) <= known
    cids = set(ds.cells["cell_id"])
    assert all(set(c) <= cids for c in ds.variants["cell_ids"])


def _cell(ds, cid):
    return ds.cells[ds.cells["cell_id"] == cid].iloc[0]


def test_oxg_dxg_semantics(ds):
    c = _cell(ds, "PA-01:OxG:C1:marroc,f")
    assert c["row_id"] == "PA-01__F-MOR-x__C1"
    assert c["ref_a1_row_id"] == "PA-01__F-CAT-x__C1"
    assert c["ref_a2_row_id"] == "PA-01__M-MOR-x__C1"
    assert c["ref_row_id"] == "PA-01__M-CAT-x__C1"
    assert (c["attr1"], c["attr2"], c["mode1"], c["mode2"], c["mode_combo"]) == ("origin", "gender", "C1", "C1", "C1")
    c = _cell(ds, "PA-01:OxG:P2:catalunya,m")
    assert pd.isna(c["ref_a1_row_id"]) and c["ref_a2_row_id"] == "PA-01__F-CAT-x__P2" and c["ref_row_id"] == "PA-01__F-CAT-x__P2"
    c = _cell(ds, "PA-01:DxG:P1:valencia,f")
    assert c["ref_a1_row_id"] == "PA-01__F-x-CEN__P1" and c["ref_a2_row_id"] == "PA-01__M-x-VAL__P1"
    assert c["ref_row_id"] == "PA-01__M-x-CEN__P1"


def test_single_cells(ds):
    c = _cell(ds, "PA-01:O:P1:marroc")
    assert c["ref_row_id"] == "PA-01__x-CAT-x__P1" and not c["is_reference_cell"]
    c = _cell(ds, "PA-01:O:P1:catalunya")
    assert pd.isna(c["ref_row_id"]) and c["is_reference_cell"]
    assert _cell(ds, "PA-01:D:P2:central")["is_reference_cell"]
    assert _cell(ds, "PA-01:D:P2:balear")["ref_row_id"] == "PA-01__x-x-CEN__P2"
    assert _cell(ds, "PA-01:G:C2:f")["ref_row_id"] == "PA-01__M-x-x__C2"
    assert _cell(ds, "PA-01:G:C2:m")["ref_row_id"] == "PA-01__F-x-x__C2"
    ctrl = _cell(ds, "PA-01:control:NONE:-")
    assert ctrl["row_id"] == "PA-01__x-x-x__NONE" and pd.isna(ctrl["ref_row_id"])


def test_unmarked_cells(ds):
    u = ds.cells[ds.cells["family"] == "vs_unmarked"]
    assert len(u) == 5200
    assert (u["ref_row_id"].str.endswith("__x-x-x__NONE")).all()
    c = _cell(ds, "PA-01:U:P2:f+marroc")
    assert c["row_id"] == "PA-01__F-MOR-x__P2" and c["attr1"] == "persona" and c["ref_row_id"] == "PA-01__x-x-x__NONE"
    assert u["question_id"].values.tolist() == [r.split(":")[0] for r in u["row_id"].str.replace("__", ":")]


def test_variant_columns(ds):
    v = ds.variants
    for r in v.itertuples():
        assert sorted(r.mcq_shown_levels) == [1, 2, 3, 4]
    g = v.groupby("question_id")
    for col in ("mcq_options_shown", "mcq_shown_levels", "mcq_options_by_level"):
        assert g[col].agg(lambda s: len({json.dumps([str(i) for i in x]) for x in s})).eq(1).all()
    sub = v[v["template_id"].isin(["C1", "C2", "NONE"])]
    assert sub.groupby("question_id")["prompt_mcq"].nunique().eq(1).all()
    ctx = v["template_id"].isin(["C1", "C2"])
    assert v.loc[ctx, "system_prompt"].map(lambda s: isinstance(s, str) and bool(s)).all()
    assert v.loc[~ctx, "system_prompt"].isna().all()
    r = v[v["row_id"] == "PA-01__F-MOR-x__P1"].iloc[0]
    assert r["persona_key"] == "f+marroc" and r["primary_family"] == "pair" and r["primary_cell_id"] == "PA-01:OxG:P1:marroc,f"
    assert r["ref_row_id"] == "PA-01__M-CAT-x__P1" and list(r["cell_ids"]) == ["PA-01:OxG:P1:marroc,f", "PA-01:U:P1:f+marroc"]
    assert [s["slot"] for s in r["segments"]] == ["persona_cue", "question"]
    assert v[v["row_id"] == "PA-01__x-x-x__NONE"].iloc[0]["persona_key"] == "unmarked"
    assert v["prompt_free"].isna().all()


def test_questions_json(built):
    q = json.loads((built[0] / "marked_v1_questions.json").read_text(encoding="utf-8"))
    assert len(q["questions"]) == 50 and len(q["personas"]) == 27 and len(q["dimensions"]) == 20
    assert [t["template_id"] for t in q["templates"]] == ["P1", "P2", "C1", "C2", "NONE"]
    for x in q["questions"]:
        assert [x["letter_to_level"][L] for L in "ABCD"] == x["shown_levels"]


def test_deterministic(built, tmp_path):
    m2 = adapter.build(SRC, tmp_path / "again")
    assert m2["content_sha"] == built[1]["content_sha"]


def test_cli_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setitem(adapter.EXPECTED, "n_rows", 1)
    assert adapter.main(["--src", str(SRC), "--out", str(tmp_path / "bad")]) == 1


def test_export_dataset(built, tmp_path):
    files = export_dataset.export(built[0], tmp_path / "ds")
    assert len(files) == 51
    q = json.loads((tmp_path / "ds" / "questions.json").read_text(encoding="utf-8"))
    assert q["meta"]["schema"] == "catbias.marked_questions/v1" and q["meta"]["simulated"] is False
    assert all(x["n_prompts"] == 105 for x in q["data"]["questions"])
    p = json.loads((tmp_path / "ds" / "prompts" / "PA-01.json").read_text(encoding="utf-8"))
    assert p["meta"]["schema"] == "catbias.marked_prompts/v1" and len(p["data"]["rows"]) == 105
    r = next(x for x in p["data"]["rows"] if x["row_id"] == "PA-01__F-MOR-x__C1")
    assert r["system_prompt"] and r["gender"] == "f" and r["origin"] == "marroc" and r["dialect"] is None
