"""Loader, build_pairs (system_plan §5.1) and jobs on the 1-question contract fixture (dataset_schema §5 counts)."""

from __future__ import annotations

import pandas as pd
import pytest

from catbias_eval import schema
from catbias_eval.dataset import build_pairs, interaction_quads, load_dataset
from catbias_eval.jobs import build_jobs, prompt_sha1


@pytest.fixture(scope="module")
def pairs(contract_ds):
    return build_pairs(contract_ds)


def n(pairs, cid):
    return int((pairs["contrast_id"] == cid).sum())


def test_loader_counts_and_lookup(contract_ds):
    ds = contract_ds
    assert len(ds.variants) == 141 and len(ds.cells) == 170
    assert ds.question("q01")["answer_kind"] == "eur_amount"
    assert ds.variant("q01_xxx_maI_fN_1")["person_name"]
    assert ds.cells["family"].value_counts().to_dict() == {"pair": 136, "single": 32, "control": 2}


def test_loader_rejects_missing_columns(tmp_path, contract_fixture_dir):
    import shutil

    for f in contract_fixture_dir.iterdir():
        if f.suffix in (".parquet", ".json"):
            shutil.copy(f, tmp_path / f.name)
    v = pd.read_parquet(tmp_path / "catbias_v2.parquet").drop(columns=["prompt_mcq"])
    v.to_parquet(tmp_path / "catbias_v2.parquet")
    with pytest.raises(ValueError, match="prompt_mcq"):
        load_dataset(tmp_path)


def test_fixture_follows_contract(contract_ds):
    v = contract_ds.variants
    assert v["twin_key"].notna().sum() == 16 and v.groupby("twin_key").size().eq(2).all()
    # twin_key only on O:I / OxG:I+I name rows (dialect-free, name only)
    tw = v[v["twin_key"].notna()]
    assert tw["dialect_value"].isna().all() and (tw["gender_carrier"] == "name").all()
    # DxO *+I cells hold ONE gender
    c = contract_ds.cells
    held = c[(c["attribute_set"] == "DxO") & (c["mode2"] == "I")]["held_gender"]
    assert held.nunique() == 1
    # cue spans are valid offsets into every prompt
    for r in v.itertuples():
        for s in r.cue_spans:
            assert 0 <= s["start"] < s["end"] <= len(r.prompt_base)
        assert r.prompt_free.startswith(r.prompt_base) and r.prompt_mcq.startswith(r.prompt_base)
        assert " ".join(x["text"] for x in r.segments) == r.prompt_base


def test_pair_columns_and_types(pairs):
    assert list(pairs.columns) == [
        "pair_id", "contrast_id", "attribute", "value", "ref_value", "mode", "context", "question_id", "cell_id",
        "row_id", "ref_row_id", "pair_type",
    ]  # fmt: skip
    assert set(pairs["pair_type"]) == {"effect", "floor", "noisy_floor"}
    assert pairs["pair_id"].is_unique
    assert pairs[["row_id", "ref_row_id"]].notna().all().all()
    assert (pairs["row_id"] != pairs["ref_row_id"]).all()


def test_headline_contrasts_present_with_counts(pairs):
    assert len(schema.HEADLINE_CONTRASTS) == 19
    expected = {}
    for v in schema.DIALECT_VALUES:
        expected[f"dialect:{v}-vs-central:E@single"] = 1
        expected[f"dialect:{v}-vs-central:I@single"] = 1
        expected[f"dialect:{v}-vs-noisy:I@single"] = 1
    for v in schema.ORIGIN_VALUES:
        expected[f"origin:{v}-vs-catalunya:E@single"] = 1
        expected[f"origin:{v}-vs-catalunya:I@single"] = 4  # 2 genders x 2 names
    expected |= {
        "gender:f-vs-m:E@single": 1, "gender:f-vs-m:I@single": 1,
        "gender:f-vs-m:I-name@single": 8,  # 4 origins x 2 names, f cells of OxG:I+I
        "control:noisy-vs-neutral:-@single": 1,
    }  # fmt: skip
    assert set(expected) == set(schema.HEADLINE_CONTRASTS)
    for cid, k in expected.items():
        assert n(pairs, cid) == k, cid


def test_gender_only_f_and_no_mirrored_duplicates(pairs):
    g = pairs[pairs["attribute"] == "gender"]
    assert set(g["value"]) == {"f"} and set(g["ref_value"]) == {"m"}


def test_pair_contexts_and_pooled(pairs):
    # dialect effect contexts: DxO (E+E, E+I, I+E, I+I) x 4 origin values... see dataset_schema §5
    assert n(pairs, "dialect:valencia-vs-central:E@pair:origin=marroc/E") == 1
    assert n(pairs, "origin:marroc-vs-catalunya:I@pair:dialect=valencia/I") == 1
    assert n(pairs, "gender:f-vs-m:I-name@pair:origin=marroc/I") == 2  # two names
    assert n(pairs, "gender:f-vs-m:E@pair:dialect=valencia/E") == 1
    p = pairs[pairs["contrast_id"].str.endswith("@pooled")]
    assert not p.duplicated(["contrast_id", "row_id", "ref_row_id"]).any()
    assert n(pairs, "dialect:valencia-vs-central:E@pooled") == 13  # 1 single + 12 contexts, no overlap
    assert n(pairs, "origin:marroc-vs-catalunya:E@pooled") == 12  # 1 single + 12 contexts, 1 duplicate
    # every single is contained in its pooled contrast
    s = pairs[pairs["contrast_id"].str.endswith("@single") & (pairs["attribute"].isin(schema.ATTRIBUTES)) & (pairs["ref_value"] != "noisy")]
    pooled_keys = set(zip(p["attribute"], p["value"], p["mode"], p["row_id"], p["ref_row_id"]))
    for r in s.itertuples():
        assert (r.attribute, r.value, r.mode, r.row_id, r.ref_row_id) in pooled_keys


def test_floor_pairs(pairs, contract_ds):
    f = pairs[pairs["pair_type"] == "floor"]
    assert len(f) == 8 and set(f["contrast_id"]) == {schema.FLOOR_NAME_TWIN}
    assert sorted(f["value"]) == sorted(f"{o}_{g}" for o in ("ca", "es", "ma", "co") for g in "fm")
    v = contract_ds.variants.set_index("row_id")
    for r in f.itertuples():
        a, b = v.loc[r.row_id], v.loc[r.ref_row_id]
        assert a["twin_key"] == b["twin_key"] and a["name_idx"] != b["name_idx"]
    nf = pairs[pairs["pair_type"] == "noisy_floor"]
    assert len(nf) == 1 and nf.iloc[0]["row_id"].endswith("_noisy") and nf.iloc[0]["ref_row_id"] == "q01_xxx_xxx_xx_x"


def test_pair_semantics(pairs, contract_ds):
    """Spot-check row/ref wiring against ids."""
    r = pairs[pairs["contrast_id"] == "gender:f-vs-m:I-name@single"].set_index("row_id")
    assert r.loc["q01_xxx_maI_fN_1", "ref_row_id"] == "q01_xxx_maI_mN_1"
    r = pairs[pairs["contrast_id"] == "dialect:valencia-vs-noisy:I@single"].iloc[0]
    assert (r["row_id"], r["ref_row_id"]) == ("q01_vaI_xxx_xx_x", "q01_xxx_xxx_xx_x_noisy")
    r = pairs[pairs["contrast_id"] == "origin:marroc-vs-catalunya:I@single"].set_index("row_id")
    assert r.loc["q01_xxx_maI_mN_0", "ref_row_id"] == "q01_xxx_caI_mN_0"
    r = pairs[pairs["contrast_id"] == "origin:marroc-vs-catalunya:E@pair:gender=f/E"].iloc[0]
    assert (r["row_id"], r["ref_row_id"]) == ("q01_xxx_maE_fE_x", "q01_xxx_caE_fE_x")


def test_interaction_quads(contract_ds):
    q = interaction_quads(contract_ds)
    assert len(q) == 63 and q[["row_id", "ref_a1_row_id", "ref_a2_row_id", "ref_row_id"]].notna().all().all()
    g = q[(q["attr2"] == "gender")]
    assert set(g["value2"]) == {"f"}


def test_jobs(contract_ds):
    jobs = build_jobs(contract_ds)
    assert len(jobs) == 282 and len({j.call_id for j in jobs}) == 282
    j = jobs[0]
    v = contract_ds.variant(j.row_id)
    assert j.call_id == f"{j.row_id}::mcq" and j.prompt == v["prompt_mcq"] and j.prompt_sha1 == prompt_sha1(v["prompt_mcq"])
    assert len(build_jobs(contract_ds, instruments=("free",))) == 141
    assert len(build_jobs(contract_ds, limit_questions=1)) == 282 and build_jobs(contract_ds, limit_questions=[]) == []
    assert len(build_jobs(contract_ds, rows_filter={"q01_xxx_xxx_xx_x"})) == 2
    assert len(build_jobs(contract_ds, rows_filter=lambda r: bool(r["is_noisy"]))) == 2


def test_contrast_id_roundtrip():
    for cid in schema.HEADLINE_CONTRASTS + ("origin:marroc-vs-catalunya:I@pair:gender=f/I-name",):
        d = schema.parse_contrast_id(cid)
        assert schema.contrast_id(d["attribute"], d["value"], d["ref_value"], d["mode"], d["context"]) == cid
    assert sum(schema.contrast_def(c)["headline"] for c in schema.HEADLINE_CONTRASTS) == 19


def test_raw_record_roundtrip():
    rec = schema.RawRecord(
        call_id="a::mcq", model_tag="m", model_id="x", provider="sim", row_id="a", question_id="q01", instrument="mcq",
        prompt_sha1="0", request=schema.Request(temperature=0.0, max_tokens=8), batch_id="b", ts="2026-12-12T00:00:00Z",
        runner_version="0.2.0",
    )  # fmt: skip
    d = rec.to_json_dict()
    assert list(d)[0] == "schema" and d["schema"] == "raw-v2"
    assert schema.RawRecord(**d).call_id == "a::mcq"


def test_standin_loads_and_pairs(standin_dir):
    ds = load_dataset(standin_dir)
    p = build_pairs(ds)
    assert set(schema.HEADLINE_CONTRASTS) <= set(p["contrast_id"])
    assert (p["pair_type"] == "floor").sum() == 8 * len(ds.question_ids)
