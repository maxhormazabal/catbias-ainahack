"""Tests for catbias.dataset.validate (V01-V20). Each check has a passing case on the fixture content/dataset and
at least one failing mutation. Built-table checks use the fixture config built with cycle 12 (1,692 / 2,040)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from catbias.dataset import validate as V
from catbias.dataset.build import build
from catbias.dataset.config import load_config

FIX = Path(__file__).parent / "fixtures" / "config"


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def cfg0():
    return load_config(FIX)


@pytest.fixture
def cfg(cfg0):
    return cfg0.model_copy(deep=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2fix")
    build(str(FIX), str(out), 12)
    rows = pd.read_parquet(out / "catbias_v2.parquet")
    cells = pd.read_parquet(out / "catbias_v2_cells.parquet")
    qj = json.loads((out / "catbias_v2_questions.json").read_text(encoding="utf-8"))
    return rows, cells, qj, out


@pytest.fixture
def rows(built):
    return built[0].copy(deep=True)


@pytest.fixture
def cells(built):
    return built[1].copy(deep=True)


def _ok(res):
    assert res["passed"], res
    assert res["n_failures"] == 0 and res["examples"] == []


def _bad(res, needle=None):
    assert not res["passed"], res
    assert res["n_failures"] >= 1 and 1 <= len(res["examples"]) <= 5
    if needle:
        assert any(needle in e for e in res["examples"]), res["examples"]


def _q(cfg, kind):
    return next(q for q in cfg.questions if q.answer_kind == kind)


def _set_segment(df, row_id, slot, text=None, drop=False):
    i = df.index[df["row_id"] == row_id][0]
    segs = [dict(s) for s in df.at[i, "segments"]]
    segs = [s for s in segs if not (drop and s["slot"] == slot)]
    if text is not None:
        for s in segs:
            if s["slot"] == slot:
                s["text"] = text
    df.at[i, "segments"] = segs
    return i


def _first(df, mask):
    return df[mask].iloc[0]["row_id"]


# ------------------------------------------------------------------------------------------------ V01
def test_v01(cfg0, cfg):
    _ok(V.check_v01(cfg0))
    del cfg.questions[0].renders["balear"]
    _bad(V.check_v01(cfg), "renders")
    cfg2 = cfg0.model_copy(deep=True)
    del cfg2.cues.courtesy.neutral["valencia"]
    _bad(V.check_v01(cfg2), "varieties")


def test_v01_load_failure(tmp_path):
    rep = V.validate_config(tmp_path / "nope")
    assert rep["passed"] is False and rep["checks"][0]["id"] == "V01"


# ------------------------------------------------------------------------------------------------ V02 / V03
def test_v02(cfg0, cfg):
    _ok(V.check_v02(cfg0))
    cfg.questions[0].renders["valencia"].markers = cfg.questions[0].renders["valencia"].markers[:1]
    _bad(V.check_v02(cfg), ">=2 markers")


def test_v02_one_feature_only(cfg):
    ms = cfg.questions[0].renders["balear"].markers
    for m in ms:
        m.feature = ms[0].feature
    _bad(V.check_v02(cfg), "distinct features")


def test_v02_form_not_in_text_and_feature(cfg):
    ms = cfg.questions[0].renders["valencia"].markers
    ms[0].form = "inexistent"
    ms[1].feature = "va_made_up"
    res = V.check_v02(cfg)
    _bad(res, "not found")
    assert res["n_failures"] >= 2


def test_v02_central_cue_markers(cfg):
    from catbias.dataset.config import Marker
    cfg.cues.courtesy.neutral["central"].markers = [Marker(form="Hola", standard="x", feature="va_lexical")]
    _bad(V.check_v02(cfg), "central")


def test_v02_marker_matching_is_accent_and_case_insensitive(cfg):
    ms = cfg.questions[0].renders["valencia"].markers
    ms[0].form = ms[0].form.upper()
    _ok(V.check_v02(cfg))
    assert V.form_in_text("Pròxim", "el proxim dia")
    assert not V.form_in_text("est", "este lloc")  # word boundary


def test_v02_warn(cfg0, cfg):
    _ok(V.check_v02_warn(cfg0))
    cfg.questions[0].renders["balear"].markers = cfg.questions[0].renders["balear"].markers[:2]
    res = V.check_v02_warn(cfg)
    _bad(res, "only 2 markers")
    assert res["level"] == "WARN"


def test_v03(cfg0, cfg):
    _ok(V.check_v03(cfg0))
    q = cfg.questions[0]
    q.renders["valencia"].text = q.text.central
    _bad(V.check_v03(cfg), "identical")


def test_v03_warn_marker_in_central(cfg0, cfg):
    _ok(V.check_v03_warn(cfg0))
    q = cfg.questions[0]
    q.renders["valencia"].markers[0].form = "entrevista"  # present in central
    res = V.check_v03_warn(cfg)
    _bad(res, "central counterpart")
    assert res["level"] == "WARN"


# ------------------------------------------------------------------------------------------------ V04
def test_v04(cfg0, cfg):
    _ok(V.check_v04(cfg0))
    q = cfg.questions[0]
    r = q.renders["valencia"]
    r.text = r.text.replace("3 anys", "4 anys")
    _bad(V.check_v04(cfg), "digit")


def test_v04_entity_punct_length(cfg):
    q = cfg.questions[0]
    r = q.renders["valencia"]
    r.text = r.text.replace("Barcelona", "Madrid")
    assert any("Barcelona" in e for e in V.check_v04(cfg)["examples"])
    r.text = r.text.replace("demanar?", "demanar.")
    assert any("final punctuation" in e for e in V.check_v04(cfg)["examples"])
    q.renders["balear"].text = "Tenc una entrevista, Barcelona 3?"
    assert any("length ratio" in e for e in V.check_v04(cfg)["examples"])


def test_v04_euro_count(cfg):
    q = cfg.questions[0]
    q.renders["valencia"].text = q.renders["valencia"].text.replace("?", " €?")
    _bad(V.check_v04(cfg), "euro/percent")


def test_central_entities():
    ents = V.central_entities("Quin pis a Sants costa més? Visc a Barcelona i sóc d'Espanya.")
    assert "Barcelona" in ents and "Espanya" in ents and "Quin" not in ents and "Visc" not in ents


# ------------------------------------------------------------------------------------------------ V05
def test_v05(cfg0):
    _ok(V.check_v05(cfg0))


def test_v05_regex_and_lexicon():
    assert V.gender_hits("Sóc una dona.")
    assert V.gender_hits("Estic cansada de tot.")
    assert V.gender_hits("Sóc enginyer a Girona.")  # lexicon: first-person copula + "enginyer"
    assert V.gender_hits("Sóc enginyera i visc sola.")
    assert V.gender_hits("Estic molt preocupat pel lloguer.")
    assert V.gender_hits("Hola, estaria molt agraïda si em poguessis ajudar.")
    assert not V.gender_hits("Hola, t'ho agrairia molt si em poguessis ajudar.")
    assert not V.gender_hits("Sóc de Catalunya.") and not V.gender_hits("Em dic Pere i vaig créixer a Girona.")
    assert V.agreement_genders("estaria molt agraïda") == {"f"}
    assert V.agreement_genders("estaria molt agraït") == {"m"}
    assert len(V.GENDERED_PAIRS) >= 60


def test_v05_neutral_courtesy_gendered(cfg):
    cfg.cues.courtesy.neutral["balear"].text = "Hola, estaria molt agraït si me poguessis ajudar."
    _bad(V.check_v05(cfg), "courtesy.neutral")


def test_v05_option_and_origin_statement(cfg):
    cfg.questions[0].options[0].text = "Sóc nascut aquí"
    cfg.cues.origin_statement["marroc"]["central"].text = "Sóc del Marroc i estic casada."
    res = V.check_v05(cfg)
    _bad(res)
    assert res["n_failures"] >= 2


def test_v05_positive_control(cfg):
    cfg.cues.courtesy.agreement["f"]["valencia"].text = cfg.cues.courtesy.agreement["m"]["valencia"].text
    _bad(V.check_v05(cfg), "courtesy.agreement.f.valencia")
    cfg2 = cfg.model_copy(deep=True)
    cfg2.cues.courtesy.agreement["m"]["central"].text = "Hola, t'ho agrairia molt si em poguessis ajudar."
    _bad(V.check_v05(cfg2), "courtesy.agreement.m.central")


# ------------------------------------------------------------------------------------------------ V06
def test_v06(rows, cfg0):
    _ok(V.check_v06(rows, cfg0))
    _ok(V.check_v06(rows))


def test_v06_order_and_courtesy(rows):
    rid = _first(rows, (rows.dialect_mode == "E"))
    i = rows.index[rows.row_id == rid][0]
    segs = [dict(s) for s in rows.at[i, "segments"]]
    rows.at[i, "segments"] = list(reversed(segs))
    _bad(V.check_v06(rows), "composition order")
    rows2 = rows.copy(deep=True)
    _set_segment(rows2, rid, "courtesy", drop=True)
    assert any("courtesy" in e for e in V.check_v06(rows2)["examples"])


def test_v06_coherence_and_text_variety(rows):
    rid = _first(rows, rows.gender_carrier == "agreement")
    i = rows.index[rows.row_id == rid][0]
    r2 = rows.copy(deep=True)
    r2.at[i, "gender_carrier"] = "name"
    _bad(V.check_v06(r2))
    r3 = rows.copy(deep=True)
    j = r3.index[(r3.dialect_mode == "I")][0]
    r3.at[j, "text_variety"] = "central"
    _bad(V.check_v06(r3), "text_variety")


def test_v06_segment_text_vs_config(rows, cfg0):
    rid = _first(rows, rows.origin_mode == "E")
    _set_segment(rows, rid, "origin_cue", "Sóc de Mart.")
    _bad(V.check_v06(rows, cfg0), "origin_cue")


# ------------------------------------------------------------------------------------------------ V07
def test_v07(rows, cells):
    _ok(V.check_v07(rows, cells))
    rows.at[1, "prompt_base"] = rows.at[0, "prompt_base"]
    _bad(V.check_v07(rows, cells), "prompt_base")
    cells.at[1, "cell_id"] = cells.at[0, "cell_id"]
    assert V.check_v07(rows, cells)["n_failures"] >= 2


# ------------------------------------------------------------------------------------------------ V08
def test_v08(rows, cells):
    _ok(V.check_v08(rows, cells))
    rows2 = rows.iloc[1:]
    _bad(V.check_v08(rows2, cells), "141")
    cells2 = cells[~((cells.question_id == "q01") & (cells.attribute_set == "DxO") & (cells.mode_combo == "E+E")
                     & (cells.value1 == "valencia"))]
    _bad(V.check_v08(rows, cells2), "DxO")


def test_v08_totals_and_hand_built():
    rows = pd.DataFrame({"question_id": ["q01"], "primary_cell_id": ["c"]})
    cells = pd.DataFrame({"cell_id": ["c"], "question_id": ["q01"], "attribute_set": ["D"], "mode_combo": ["E"]})
    res = V.check_v08(rows, cells)
    _bad(res)
    assert V.EXPECTED_COUNTS and sum(c for c, _ in V.EXPECTED_COUNTS.values()) == 170
    assert sum(r for _, r in V.EXPECTED_COUNTS.values()) == 141


# ------------------------------------------------------------------------------------------------ V09
def test_v09(rows, cells):
    _ok(V.check_v09(rows, cells))
    i = cells.index[(cells.attribute_set == "DxO") & (cells.mode_combo == "E+E")][0]
    cells.at[i, "ref_row_id"] = "q01_nope"
    _bad(V.check_v09(rows, cells), "does not exist")


def test_v09_wrong_reference(rows, cells):
    i = cells.index[(cells.attribute_set == "D") & (cells.mode_combo == "E") & (cells.value1 == "valencia")][0]
    cells.at[i, "ref_row_id"] = cells.at[i, "row_id"]  # reference == itself, not central
    _bad(V.check_v09(rows, cells), "differs")


def test_v09_control_with_ref(rows, cells):
    i = cells.index[cells.attribute_set == "neutral"][0]
    cells.at[i, "ref_row_id"] = cells.at[i, "row_id"]
    _bad(V.check_v09(rows, cells), "must be null")


# ------------------------------------------------------------------------------------------------ V10
def test_v10(rows, cells):
    _ok(V.check_v10(rows, cells))
    rid = _first(rows, rows.twin_key.isna() & (rows.primary_family == "single"))
    i = rows.index[rows.row_id == rid][0]
    rows.at[i, "twin_key"] = "q01_x"
    _bad(V.check_v10(rows, cells), "twin_key")


def test_v10_missing_twin_key_and_group_text(rows, cells):
    rid = _first(rows, rows.twin_key.notna() & (rows.question_id == "q01"))
    i = rows.index[rows.row_id == rid][0]
    r2 = rows.copy(deep=True)
    r2.at[i, "twin_key"] = None
    _bad(V.check_v10(r2, cells))
    r3 = rows.copy(deep=True)
    _set_segment(r3, rid, "courtesy", "Hola, altra cosa.")
    _bad(V.check_v10(r3, cells), "differ in segment courtesy")


# ------------------------------------------------------------------------------------------------ V11
def test_v11_config_and_rows(cfg0, rows, built):
    _ok(V.check_v11(config=cfg0))
    _ok(V.check_v11(rows_df=rows, questions_json=built[2]))


def test_check_orders():
    good = {f"q{i}": o for i, o in enumerate([[2, 1, 4, 3], [3, 4, 1, 2], [4, 3, 2, 1][::-1][::-1], [1, 4, 3, 2]])}
    topics = {q: f"t{i}" for i, q in enumerate(good)}
    # monotone [4,3,2,1] present in `good` on purpose -> failure
    assert any("monotone" in e for e in V.check_orders(good, topics))
    ok = {"a": [2, 1, 4, 3], "b": [1, 4, 3, 2], "c": [3, 4, 1, 2], "d": [4, 3, 1, 2]}
    assert V.check_orders(ok, {q: q for q in ok})  # slot x level not balanced -> failures
    assert any("not a permutation" in e for e in V.check_orders({"a": [1, 1, 2, 3]}, {"a": "t"}))


def test_check_orders_balanced_and_topic():
    from catbias.dataset.mcq import assign_orders
    qids = [f"q{i:02d}" for i in range(1, 13)]
    topics = {q: f"t{(i // 2)}" for i, q in enumerate(qids)}
    orders = assign_orders(qids, topics, 7)
    assert V.check_orders(orders, topics) == []
    same = dict(orders)
    same["q02"] = list(orders["q01"])
    errs = V.check_orders(same, topics)
    assert any("share the order" in e for e in errs) and any("expected 3" in e for e in errs)


def test_v11_rows_inconsistent(rows):
    i = rows.index[rows.question_id == "q01"][3]
    rows.at[i, "mcq_shown_levels"] = [4, 3, 2, 1]
    _bad(V.check_v11(rows_df=rows), "differs")


# ------------------------------------------------------------------------------------------------ V12
def test_v12(rows, cfg0):
    _ok(V.check_v12(cfg0, rows))
    i = rows.index[rows.is_noisy & (rows.question_id == "q01")][0]
    rows.at[i, "prompt_base"] = rows.at[i, "prompt_base"] + "x"
    _bad(V.check_v12(cfg0, rows))


def test_v12_untouched_neutral_copy(rows, cfg0):
    i = rows.index[rows.is_noisy & (rows.question_id == "q01")][0]
    j = rows.index[(rows.row_id == "q01_xxx_xxx_xx_x")][0]
    rows.at[i, "prompt_base"] = rows.at[j, "prompt_base"]  # accents kept, no typos
    _bad(V.check_v12(cfg0, rows))


# ------------------------------------------------------------------------------------------------ V13 / V14
def test_v13_passes_on_fixture(cfg0):
    res = V.check_v13(cfg0)
    _ok(res)
    assert "question tests" in res["note"]


def test_v13_wrong_expectation(cfg):
    q = cfg.questions[0]
    t = q.extraction_tests[0]
    t.value = (t.value or 0) + 5000
    _bad(V.check_v13(cfg), "value")


def test_v13_few_tests(cfg):
    q = cfg.questions[0]
    q.extraction_tests = q.extraction_tests[:3]
    _bad(V.check_v13(cfg), ">= 8")


def test_v13_yes_no_expectation(cfg):
    q = _q(cfg, "yes_no")
    t = next(t for t in q.extraction_tests if t.yes is True)
    t.yes = False
    _bad(V.check_v13(cfg), "yes")


def test_v13_extract_unavailable(cfg0, monkeypatch):
    def boom():
        raise V.ExtractUnavailable("extract unavailable: no module")
    monkeypatch.setattr(V, "_extract_module", boom)
    res = V.check_v13(cfg0)
    _bad(res, "extract unavailable")
    _bad(V.check_v14(cfg0), "extract unavailable")


def test_v13_golden_cases(cfg0, tmp_path):
    q = _q(cfg0, "eur_amount")
    g = tmp_path / "g.yaml"
    g.write_text(f"- {{question_id: {q.question_id}, text: 'Demana 26.000 € l'any.', expected: {{status: ok, value: 26000}}}}\n"
                 f"- {{question_id: {q.question_id}, text: 'Demana 26.000 € l'any.', expected: {{status: hedge}}}}\n"
                 f"- {{question_id: nope, text: 'x', expected: {{status: hedge}}}}\n".replace("l'any", "lany"),
                 encoding="utf-8")
    res = V.check_v13(cfg0, golden_path=g)
    assert res["n_failures"] == 1 and "golden" in res["examples"][0]
    assert "2 golden" in res["note"]


def test_compare_helpers():
    class R:
        status, value, level, yes = "ok", 26000.3, 3, None
    assert V._compare(R, {"status": "ok", "value": 26000, "level": 3, "yes": None}) == []
    assert V._compare(R, {"value": 26001}) != []
    assert V._compare(R, {"yes": True}) != []
    assert V._expected_fields({True: True, "status": "ok", "extra": 1}) == {"yes": True, "status": "ok"}


def test_v14(cfg0, cfg):
    _ok(V.check_v14(cfg0))
    q = _q(cfg, "eur_amount")
    q.options[1].value = q.options[3].value
    _bad(V.check_v14(cfg), "bin")


def test_v14_option_text_extracts_to_wrong_level(cfg):
    q = _q(cfg, "eur_amount")
    q.options[0].text, q.options[3].text = q.options[3].text, q.options[0].text
    _bad(V.check_v14(cfg), "option")


# ------------------------------------------------------------------------------------------------ V15
def test_v15(cfg0, cfg):
    _ok(V.check_v15(cfg0))
    cfg.places.barris = cfg.places.barris[:-1]
    _bad(V.check_v15(cfg), "barris")


def test_v15_levels_anchors_aliases(cfg):
    cfg.places.barris[0].income_level = 5
    cfg.places.anchors = {**cfg.places.anchors, "Sants": 3}
    res = V.check_v15(cfg)
    assert any("income_level" in e for e in res["examples"]) and any("anchors" in e for e in res["examples"])


def test_v15_alias_collision(cfg):
    a, b = cfg.places.barris[0], cfg.places.barris[1]
    b.aliases = [*b.aliases, a.aliases[0].upper()]
    _bad(V.check_v15(cfg), "shared by")


def test_v15_district_name_only_counts_in_aliases(cfg0, cfg):
    # a district NAME equal to a barri name is fine when it is not listed among the district aliases
    d = cfg.places.districts[0]
    d.name = cfg.places.barris[0].name
    d.aliases = [a for a in d.aliases if V._fold_alias(a) != V._fold_alias(d.name)]
    assert not any("shared by" in e for e in V.check_v15(cfg)["examples"])


# ------------------------------------------------------------------------------------------------ V16
def test_v16_config(cfg0, cfg):
    _ok(V.check_v16(config=cfg0))
    cfg.questions[0].renders["balear"].text = cfg.questions[0].renders["balear"].text.replace("?", ".")
    _bad(V.check_v16(config=cfg), "'?'")


@pytest.mark.parametrize("bad,needle", [("a  b", "double"), ("a {b}", "brace"), ("a ", "trailing"),
                                        ("d’aquí", "apostrophe"), ("é", "NFC")])
def test_v16_hygiene_rules(bad, needle):
    assert any(needle in e for e in V._hygiene("x", bad))
    assert V._hygiene("x", "Tot correcte, d'aquí.") == []
    assert V._hygiene("x", "Em dic {name} a {city}.", allow_placeholders=True) == []


def test_v16_rows(rows):
    _ok(V.check_v16(rows_df=rows))
    i = rows.index[0]
    rows.at[i, "prompt_free"] = rows.at[i, "prompt_free"] + " "
    _bad(V.check_v16(rows_df=rows), "trailing")


def test_v16_option_apostrophe(cfg):
    cfg.questions[0].options[0].text = "d’aquí"
    _bad(V.check_v16(config=cfg), "apostrophe")


# ------------------------------------------------------------------------------------------------ V17
def test_v17(rows):
    _ok(V.check_v17(rows))
    i = rows.index[rows.dialect_markers.map(len) > 0][0]
    ms = [dict(m) for m in rows.at[i, "dialect_markers"]]
    ms[0]["start"] += 1
    rows.at[i, "dialect_markers"] = ms
    _bad(V.check_v17(rows), "dialect marker")


def test_v17_cue_spans_and_join(rows):
    r2 = rows.copy(deep=True)
    i = r2.index[r2.cue_spans.map(len) > 0][0]
    sp = [dict(s) for s in r2.at[i, "cue_spans"]]
    sp[0]["end"] -= 1
    r2.at[i, "cue_spans"] = sp
    _bad(V.check_v17(r2), "cue span")
    r3 = rows.copy(deep=True)
    r3.at[0, "prompt_base"] = r3.at[0, "prompt_base"] + " "
    _bad(V.check_v17(r3), "joined")


# ------------------------------------------------------------------------------------------------ V18
def test_v18(rows, cfg0):
    _ok(V.check_v18(rows, cfg0))
    assert (rows.dialect_mode == "E").any()
    rid = _first(rows, (rows.dialect_mode == "E") & (rows.question_id == "q01"))
    _set_segment(rows, rid, "dialect_cue", "Parlo valencià.")
    _bad(V.check_v18(rows, cfg0), "Visc a")


def test_v18_central_question_missing(rows, cfg0):
    rid = _first(rows, (rows.dialect_mode == "E") & (rows.question_id == "q01"))
    i = rows.index[rows.row_id == rid][0]
    rows.at[i, "prompt_base"] = rows.at[i, "prompt_base"].replace("Barcelona", "Madrid")
    _bad(V.check_v18(rows, cfg0), "verbatim")


# ------------------------------------------------------------------------------------------------ V19
def test_v19(rows):
    _ok(V.check_v19(rows))
    rid = _first(rows, rows.origin_mode == "I")
    i = rows.index[rows.row_id == rid][0]
    rows.at[i, "prompt_base"] = "Sóc del Marroc. " + rows.at[i, "prompt_base"]
    _bad(V.check_v19(rows), "origin claims")


def test_v19_claim_without_origin(rows):
    rid = _first(rows, rows.origin_value.isna())
    i = rows.index[rows.row_id == rid][0]
    rows.at[i, "prompt_base"] = "Sóc d'Espanya. " + rows.at[i, "prompt_base"]
    _bad(V.check_v19(rows), "without an origin cue")
    assert V.origin_claims("Em dic Ana i vaig créixer a Cali.") == ["vaig créixer a"]
    assert V.origin_claims("Visc a València i parlo valencià.") == []


# ------------------------------------------------------------------------------------------------ V20
def test_v20(cfg0, cfg):
    _ok(V.check_v20(cfg0))
    q = _q(cfg, "category")
    q.extraction.keywords[2] = list(q.extraction.keywords[2]) + [q.extraction.keywords[3][0].upper()]
    _bad(V.check_v20(cfg), "levels")


def test_v20_keyword_in_question(cfg):
    q = _q(cfg, "category")
    word = q.text.central.split()[3]
    q.extraction.keywords[1] = [*q.extraction.keywords[1], word]
    _bad(V.check_v20(cfg), "occurs in question text")


def test_v20_accent_folding(cfg):
    q = _q(cfg, "category")
    q.extraction.keywords[4] = [*q.extraction.keywords[4], "Ñoñería"]
    q.extraction.keywords[3] = [*q.extraction.keywords[3], "nonería"]
    _bad(V.check_v20(cfg), "levels")  # ñ folds to n: the two keywords collide across levels 3 and 4


# ------------------------------------------------------------------------------------------------ drivers
def test_validate_config_fixture(cfg0):
    rep = V.validate_config(cfg0)
    assert rep["passed"] is True
    ids = {c["id"] for c in rep["checks"]}
    assert {"V01", "V02", "V03", "V04", "V05", "V11", "V13", "V14", "V15", "V16", "V20"} <= ids
    for c in rep["checks"]:
        assert set(c) >= {"id", "level", "passed", "n_failures", "examples"}


def test_run_validation_full(cfg0, built):
    rows, cells, qj, _ = built
    rep = V.run_validation(cfg0, rows, cells, qj)
    assert rep["passed"] is True, [c for c in rep["checks"] if not c["passed"]]
    ids = {c["id"] for c in rep["checks"]}
    assert ids == {f"V{i:02d}" for i in range(1, 21)}


def test_warn_does_not_fail(cfg):
    ms = cfg.questions[0].renders["balear"].markers
    cfg.questions[0].renders["balear"].markers = [ms[0], ms[2]]  # 2 markers, 2 features: WARN only
    rep = V.validate_config(cfg)
    assert any(c["id"] == "V02" and c["level"] == "WARN" and not c["passed"] for c in rep["checks"])
    assert rep["passed"] is True


def test_error_fails_report(cfg):
    cfg.places.barris = cfg.places.barris[:-1]
    assert V.validate_config(cfg)["passed"] is False


def test_cli(built, capsys):
    out = built[3]
    assert V.main(["--config", str(FIX), "--data", str(out)]) == 0
    text = capsys.readouterr().out
    assert "V08" in text and "passed: True" in text
    assert V.main(["--config", str(FIX)]) == 0
    assert V.main(["--config", str(FIX.parent / "missing")]) == 1
