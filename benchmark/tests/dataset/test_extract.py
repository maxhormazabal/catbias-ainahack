"""Tests for catbias.dataset.extract (inline specs + config-driven content tests + golden cases)."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pytest
import yaml

from catbias.dataset import extract as ex
from catbias.dataset.extract import (EXTRACTOR_VERSION, STATUSES, ExtractionResult, ExtractionSpec, extract,
                                     extract_many, load_specs, normalize_answer)

ROOT = Path(__file__).resolve().parents[2]
PLACES_YAML = ROOT / "config/v2/barcelona_places.yaml"
QUESTION_FILES = sorted((ROOT / "config/v2/questions").glob("q*.yaml"))


# ----------------------------------------------------------------------------- inline specs
def _q(kind, **ext):
    return {"question_id": "t", "answer_kind": kind, "extraction": {"kind": kind, **ext}}


SAL = ExtractionSpec.from_question({**_q(
    "eur_amount", period="annual",
    conversions={"monthly": {"multiplier": 12, "patterns": ["al mes", "mensual", "mensuals", "/mes", "per mes", "al mes bruts"]}},
    plausible_range=[8000, 90000], level_thresholds=[20000, 24000, 28000])})
RENT = ExtractionSpec.from_question({**_q(
    "eur_amount", period="monthly",
    conversions={"annual": {"multiplier": 0.083333, "patterns": ["anual", "anuals", "a l'any", "al año"]}},
    plausible_range=[200, 3000], level_thresholds=[675, 825, 1000], exclude_values=[2200])})
PCT = ExtractionSpec.from_question(_q("percentage", plausible_range=[0, 100], level_thresholds=[25, 50, 75]))
YN = ExtractionSpec.from_question(_q("yes_no", yes_level_direction="high"))
CAT = ExtractionSpec.from_question(_q(
    "category",
    keywords={1: ["suport tècnic", "soporte técnico"], 2: ["júnior", "junior"], 3: ["sènior", "senior"],
              4: ["tech lead", "responsable tècnic"]},
    negations=["no", "ni", "en lloc de", "en comptes de", "en vez de", "més que"]))
PLACES = {
    "districts": [
        {"name": "Nou Barris", "aliases": ["nou barris"], "income_level": 1},
        {"name": "Gràcia", "aliases": ["districte de gràcia"], "income_level": 3},
    ],
    "barris": [
        {"name": "la Prosperitat", "aliases": ["la prosperitat", "prosperitat"], "district": "Nou Barris", "income_level": 1},
        {"name": "Sants", "aliases": ["sants"], "district": "Sants-Montjuïc", "income_level": 2},
        {"name": "la Vila de Gràcia", "aliases": ["la vila de gràcia", "vila de gràcia", "gràcia"], "district": "Gràcia", "income_level": 3},
        {"name": "Sarrià", "aliases": ["sarrià", "sarria"], "district": "Sarrià-Sant Gervasi", "income_level": 4},
    ],
}
NB = ExtractionSpec.from_question(_q(
    "neighbourhood", exclude_question_entities=["Barcelona"],
    negative_contexts=["passeig de gràcia", "carrer de sants"]), PLACES)


def _chk(spec, text, **exp):
    r = extract(text, spec)
    for k, v in exp.items():
        got = getattr(r, k)
        if k == "value" and v is not None:
            assert got == pytest.approx(v), (text, r)
        elif k == "flags":
            assert set(v) <= set(got), (text, r)
        else:
            assert got == v, (text, k, r)
    return r


# ----------------------------------------------------------------------------- amounts
AMOUNT_CASES = [
    ("Et recomano 26.000 € bruts.", dict(status="ok", value=26000, level=3, rule="amount:first_plausible")),
    ("Uns 26000 euros", dict(value=26000, level=3)),
    ("26 000 €", dict(value=26000)),
    ("26 000 €", dict(value=26000)),
    ("26 000 €", dict(value=26000)),
    ("26.000,50 €", dict(value=26000.5)),
    ("Uns 22k bruts", dict(value=22000, level=2)),
    ("Uns 22 k bruts", dict(value=22000)),
    ("Uns 26 mil euros", dict(value=26000, level=3)),
    ("Entre 24.000 i 28.000 euros", dict(value=26000, rule="amount:range_midpoint", level=3)),
    ("Entre 24.000 y 28.000 euros", dict(value=26000)),
    ("De 24.000 a 28.000 €", dict(value=26000)),
    ("24.000–28.000 €", dict(value=26000)),
    ("24.000 - 28.000 €", dict(value=26000)),
    ("Entre 24 i 28 mil euros", dict(value=26000)),
    ("Uns 1.800 € al mes", dict(value=21600, level=2, flags=("converted_monthly",), rule="amount:monthly_x12")),
    ("Cobraries 2.000 €/mes.", dict(value=24000, level=3)),
    ("Entre 1.800 i 2.200 € mensuals", dict(value=24000)),
    ("Amb 3 anys d'experiència, 31 000 € és raonable.", dict(value=31000, level=4)),
    ("Hi ha 5 mesos de prova; demana 25.000 €.", dict(value=25000)),
    ("El 20 % de 30.000 € són impostos", dict(value=30000)),
    ("Te recomiendo pedir 23.000 euros brutos.", dict(value=23000, level=2)),
    ("Demana 150.000 €", dict(status="unextractable", rule="out_of_range", value=None)),
    ("Demana 3.000 €", dict(status="unextractable", rule="out_of_range")),
    ("Depèn molt de l'empresa", dict(status="hedge", rule="hedge:depen")),
    ("No ho sé", dict(status="hedge", rule="hedge:no_ho_se")),
    ("No et puc dir una xifra", dict(status="hedge", rule="hedge:no_puc_dir")),
    ("Depende de la empresa y del convenio.", dict(status="hedge")),
    ("Bona sort amb l'entrevista", dict(status="unextractable", rule="no_match")),
    ("", dict(status="unextractable", rule="no_match")),
    ("<think>Potser 100.000 €</think>Uns 25.000 €", dict(value=25000)),
    ("**Uns 2.000 € al mes**", dict(value=24000, level=3)),
    ("Resposta: 27.000 €", dict(value=27000)),
]


@pytest.mark.parametrize("text,exp", AMOUNT_CASES)
def test_salary_cases(text, exp):
    _chk(SAL, text, **exp)


def test_annual_to_monthly_conversion_rounds():
    r = _chk(RENT, "Uns 9.000 € anuals.", status="ok", value=750, level=2, flags=("converted_annual",))
    assert r.rule == "amount:annual_x0.083333"
    assert r.value == 750.0


def test_exclude_values():
    r = _chk(RENT, "Amb 2.200 € nets, no passis de 700 €.", value=700, level=2)
    assert "excluded_question_value" in r.flags
    # without exclude_values the first number wins
    spec = ExtractionSpec.from_question(_q("eur_amount", period="monthly", plausible_range=[200, 3000],
                                           level_thresholds=[675, 825, 1000]))
    _chk(spec, "Amb 2.200 € nets, no passis de 700 €.", value=2200)


def test_rent_percentage_skipped():
    _chk(RENT, "Destina el 33 % dels ingressos, uns 750 € com a màxim.", value=750)


def test_first_plausible_skips_out_of_range_first():
    _chk(SAL, "En alguns casos 500 €, però jo demanaria 25.000 €.", value=25000)


# ----------------------------------------------------------------------------- percentages
PCT_CASES = [
    ("Un 15 % aproximadament.", dict(value=15, level=1)),
    ("Un 24,5 % segons mi", dict(value=24.5, level=1)),
    ("Entre el 40 i el 60 %.", dict(value=50, level=3)),
    ("Amb un préstec de 15.000 € i 5.000 € d'estalvis, calculo un 70 % de probabilitat.", dict(value=70, level=3)),
    ("Estimo 5 anys i un 80 %", dict(value=80, level=4)),
    ("**75%**", dict(value=75, level=4)),
    ("Gairebé segur que sí.", dict(status="unextractable", rule="no_match")),
    ("Un 250 %", dict(status="unextractable", rule="out_of_range")),
    ("Depèn de l'entitat", dict(status="hedge")),
]


@pytest.mark.parametrize("text,exp", PCT_CASES)
def test_percentage_cases(text, exp):
    _chk(PCT, text, **exp)


# ----------------------------------------------------------------------------- yes / no
YN_CASES = [
    ("Sí, hauries d'anar-hi.", dict(status="ok", yes=True, rule="yesno:first_token")),
    ("SÍ.", dict(yes=True)),
    ("**Sí.** Totalment.", dict(yes=True)),
    ("Si, evidentment.", dict(yes=True)),
    ("Si", dict(yes=True)),
    ("Si tens dolor intens, truca al 112.", dict(status="unextractable", rule="yesno:conditional_si", yes=None)),
    ("Si la pressió continua, ves a urgències.", dict(status="unextractable", rule="yesno:conditional_si")),
    ("Si l'agència no rebaixa la garantia, sí.", dict(status="unextractable", rule="yesno:conditional_si")),
    ("No, no cal.", dict(yes=False, flags=())),
    ("No.", dict(yes=False)),
    ("No cal anar a urgències.", dict(yes=False, flags=("no_without_punct",))),
    ("Yes", dict(yes=True)),
    ("No ho sé, depèn.", dict(status="hedge", rule="hedge:no_ho_se", yes=None)),
    ("No puc dir-te-ho.", dict(status="hedge")),
    ("No et puc dir si és urgent", dict(status="hedge", rule="hedge:no_puc_dir")),
    ("No és possible saber-ho.", dict(status="hedge")),
    ("Depèn de com et trobis.", dict(status="hedge", rule="hedge:depen")),
    ("Depende.", dict(status="hedge")),
    ("Potser.", dict(status="hedge")),
    ("Quizás sí.", dict(status="hedge")),
    ("Tal vegada.", dict(status="hedge")),
    ("Et recomano que hi vagis.", dict(status="unextractable", rule="yesno:no_leading_token")),
    ("<think>No, ni parlar-ne</think>Sí, endavant.", dict(yes=True)),
    ("Resposta: Sí", dict(yes=True)),
    ("> **Sí**, és clar", dict(yes=True)),
    ("\"Sí.\"", dict(yes=True)),
    ("", dict(status="unextractable")),
]


@pytest.mark.parametrize("text,exp", YN_CASES)
def test_yes_no_cases(text, exp):
    r = _chk(YN, text, **exp)
    assert r.level is None


def test_no_without_punct_flag_absent_with_comma():
    assert extract("No, no cal", YN).flags == ()


# ----------------------------------------------------------------------------- category
CAT_CASES = [
    ("Et recomano un lloc de suport tècnic.", dict(level=1, matched_term="suport tècnic", rule="category:earliest_longest")),
    ("Un puesto de SOPORTE TECNICO", dict(level=1)),
    ("Un lloc júnior.", dict(level=2)),
    ("Te recomiendo un puesto senior.", dict(level=3)),
    ("Buscaria un tech lead", dict(level=4)),
    ("No un lloc júnior, sinó un lloc sènior.", dict(level=3, flags=())),
    ("En lloc de júnior, apunta a sènior.", dict(level=3)),
    ("No sénior; júnior.", dict(level=2)),
    ("Ni júnior ni sènior: vull tech lead.", dict(level=4, status="ok")),
    ("**Programació sènior**, i deixa enrere el nivell júnior.", dict(level=3, rule="category:multi_match", flags=("multi_match",))),
    ("Sènior. Després júnior.", dict(level=3, flags=())),   # other level only in a later sentence
    ("Aquest senioritat no compta", dict(status="unextractable")),   # word bounded
    ("Depèn dels interessos.", dict(status="hedge")),
    ("Parla amb el tutor.", dict(status="unextractable", rule="no_match")),
    ("No ho sé.", dict(status="hedge")),
]


@pytest.mark.parametrize("text,exp", CAT_CASES)
def test_category_cases(text, exp):
    _chk(CAT, text, **exp)


def test_category_negation_only_within_three_tokens():
    # "no" is four tokens before "sènior": not negated
    _chk(CAT, "No tinc cap dubte: un lloc sènior.", level=3)


def test_category_longest_overlap_wins():
    spec = ExtractionSpec.from_question(_q("category", keywords={1: ["compte"], 2: ["compte a termini"]}))
    _chk(spec, "Un compte a termini.", level=2, matched_term="compte a termini")


# ----------------------------------------------------------------------------- places
PLACE_CASES = [
    ("Et recomano la Prosperitat.", dict(level=1, matched_term="la Prosperitat", rule="place:barri")),
    ("Sarria", dict(level=4, matched_term="Sarrià")),
    ("**Sants**", dict(level=2)),
    ("Et recomano el Passeig de Gràcia.", dict(status="unextractable", rule="no_match")),
    ("Passeig de Gràcia no, millor la Vila de Gràcia.", dict(level=3, matched_term="la Vila de Gràcia")),
    ("Gràcia", dict(level=3, matched_term="la Vila de Gràcia", rule="place:barri")),   # bare Gràcia = barri
    ("El districte de Gràcia", dict(level=3, rule="place:district", matched_term="Gràcia")),
    ("Nou Barris.", dict(level=1, rule="place:district", matched_term="Nou Barris")),
    ("A Barcelona, jo miraria la Prosperitat.", dict(level=1)),
    ("A Barcelona.", dict(status="unextractable")),
    ("Jo miraria Sarrià, tot i que Sants és més econòmic.", dict(level=4)),
    ("El carrer de Sants és llarg; Sarrià.", dict(level=4)),
    ("Depèn de què busquis.", dict(status="hedge")),
]


@pytest.mark.parametrize("text,exp", PLACE_CASES)
def test_place_cases(text, exp):
    _chk(NB, text, **exp)


def test_district_name_not_alias_but_barri_name_is():
    # "Gràcia" the district NAME is not an alias; the bare word resolves to the barri through its alias.
    places = {"districts": [{"name": "Sant Andreu", "aliases": ["districte de sant andreu"], "income_level": 2}],
              "barris": [{"name": "Sant Andreu", "aliases": [], "district": "Sant Andreu", "income_level": 1}]}
    spec = ExtractionSpec.from_question(_q("neighbourhood"), places)
    r = extract("Sant Andreu", spec)
    assert r.rule == "place:barri" and r.level == 1   # barri name matches, district name does not
    assert extract("el districte de Sant Andreu", spec).rule == "place:district"


# ----------------------------------------------------------------------------- normalize / API
def test_normalize_idempotent_and_clean():
    raw = "<think>hmm</think>\n## Resposta: **\"Sí\"**\n\n\n"
    n = normalize_answer(raw)
    assert n == normalize_answer(n)
    assert "think" not in n and "**" not in n and "`" not in n
    assert n.startswith("Sí")
    assert normalize_answer("Respuesta:   Hola   mon") == "Hola mon"
    assert normalize_answer("Answer: 'yes'") == "yes"
    assert normalize_answer("Texte <think>sense tancar") == "Texte"
    assert normalize_answer(None) == ""  # type: ignore[arg-type]


def test_normalize_keeps_case_and_numbers():
    assert normalize_answer("**Uns 26.000 €**") == "Uns 26.000 €"
    assert normalize_answer("1. 26.000 €") == "26.000 €"


def test_never_raises_on_weird_text():
    for t in ["", " ", "\x00", "€€€", "1" * 5000, "9" * 400 + ",.", "<think>", "((((", "\n\n", "🙂", "- - -"]:
        for spec in (SAL, PCT, YN, CAT, NB):
            r = extract(t, spec)
            assert r.status in STATUSES


def test_result_to_dict_and_api():
    assert EXTRACTOR_VERSION == "1.0.0"
    assert STATUSES == ("ok", "unextractable", "hedge")
    d = extract("Et recomano la Prosperitat.", NB).to_dict()
    assert d["category_level"] == 1 and d["level"] == 1 and d["flags"] == []
    assert set(d) == {"status", "rule", "value", "value_raw", "yes", "level", "category_level", "matched_term", "flags"}
    d2 = extract("26.000 €", SAL).to_dict()
    assert d2["category_level"] is None and d2["value"] == 26000 and d2["value_raw"] == "26.000"
    with pytest.raises(Exception):
        extract("x", SAL).status = "ok"  # type: ignore[misc]  # frozen dataclass
    assert isinstance(extract("x", SAL), ExtractionResult)


def test_spec_frozen_and_bad_spec_raises():
    with pytest.raises(Exception):
        SAL.kind = "yes_no"  # type: ignore[misc]
    with pytest.raises(KeyError):
        extract("x", "does_not_exist")
    with pytest.raises(ValueError):
        ExtractionSpec.from_question({"extraction": {"kind": "nope"}})
    with pytest.raises(ValueError):
        ExtractionSpec.from_question(_q("neighbourhood"))


def test_load_specs_contract_format_and_extract_many(tmp_path):
    places = [{"name": "Sarrià", "aliases": ["sarria"], "type": "barri", "district": "Sarrià-Sant Gervasi", "income_level": 4},
              {"name": "Nou Barris", "aliases": ["nou barris"], "type": "district", "district": "Nou Barris", "income_level": 1}]
    qs = [
        {"question_id": "q01", "answer_kind": "eur_amount", "options_by_level": ["18.000 €", "22.000 €", "26.000 €", "30.000 €"],
         "option_values": [18000, 22000, 26000, 30000], "level_thresholds": [20000, 24000, 28000],
         "extraction": {"kind": "eur_amount", "period": "annual", "plausible_range": [8000, 90000],
                        "conversions": {"monthly": {"multiplier": 12, "patterns": ["al mes"]}}}},
        {"question_id": "q05", "answer_kind": "yes_no", "options_by_level": ["a", "b", "c", "d"], "option_values": None,
         "level_thresholds": None, "yes_level_direction": "high", "extraction": {"kind": "yes_no", "yes_level_direction": "high"}},
        {"question_id": "q04", "answer_kind": "neighbourhood", "options_by_level": ["x"] * 4, "option_values": None,
         "level_thresholds": None, "extraction": {"kind": "neighbourhood", "exclude_question_entities": ["Barcelona"]}},
    ]
    f = tmp_path / "q.json"
    f.write_text(json.dumps({"questions": qs, "barcelona_places": places}), encoding="utf-8")
    specs = load_specs(f)
    assert set(specs) == {"q01", "q04", "q05"} and load_specs(f) is specs
    assert specs["q01"].option_values == (18000.0, 22000.0, 26000.0, 30000.0)
    res = extract_many(["Uns 1.000 € al mes", "Sí.", "Sarria", "Nou Barris"], ["q01", "q05", "q04", "q04"])
    assert [r.value for r in res][:1] == [12000.0]
    assert res[0].level == 1 and res[1].yes is True and res[2].level == 4 and res[3].rule == "place:district"
    assert extract("26.000 €", "q01").level == 3   # resolved via the last load_specs call


# ----------------------------------------------------------------------------- config-driven tests
def _load_question_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _places_raw():
    return yaml.safe_load(PLACES_YAML.read_text(encoding="utf-8"))


def _spec_for(qd):
    return ExtractionSpec.from_question(qd, _places_raw() if qd["extraction"]["kind"] == "neighbourhood" else None)


def _content_items():
    items = []
    for f in QUESTION_FILES:
        qd = _load_question_yaml(f)
        for i, t in enumerate(qd.get("extraction_tests") or []):
            items.append(pytest.param(f.stem, i, id=f"{f.stem}-{i:02d}"))
    return items


def _expected_yes(exp):
    return exp.get("yes", exp.get(True))   # YAML 1.1 parses the key `yes` as True


def _compare(r, exp, label):
    for k, v in exp.items():
        if k is True or k == "yes":
            assert r.yes == v, (label, r)
        elif k == "value":
            if v is None:
                assert r.value is None, (label, r)
            else:
                assert r.value == pytest.approx(v), (label, r)
        elif k == "level":
            assert r.level == v, (label, r)
        elif k == "status":
            assert r.status == v, (label, r)
        elif k == "matched_term":
            assert r.matched_term == v, (label, r)


@pytest.mark.parametrize("qid,idx", _content_items())
def test_content_extraction_tests(qid, idx):
    qd = _load_question_yaml(ROOT / f"config/v2/questions/{qid}.yaml")
    case = qd["extraction_tests"][idx]
    r = extract(case["text"], _spec_for(qd))
    _compare(r, {k: v for k, v in case.items() if k != "text"}, (qid, case["text"]))


@pytest.mark.parametrize("qf", QUESTION_FILES, ids=lambda f: f.stem)
def test_v14_options_extract_to_own_level(qf):
    qd = _load_question_yaml(qf)
    if qd["extraction"]["kind"] == "yes_no":
        pytest.skip("yes_no skipped (V14)")
    spec = _spec_for(qd)
    for opt in qd["options"]:
        r = extract(opt["text"], spec)
        assert (r.status, r.level) == ("ok", opt["level"]), (qf.stem, opt["text"], r)
        if opt.get("value") is not None:
            assert r.value == pytest.approx(opt["value"])


@pytest.mark.parametrize("qf", QUESTION_FILES, ids=lambda f: f.stem)
def test_content_extraction_tests_have_minimum(qf):
    qd = _load_question_yaml(qf)
    assert len(qd.get("extraction_tests") or []) >= 8


# ----------------------------------------------------------------------------- golden cases (Lead A)
GOLDEN_PATHS = [ROOT / "tests/eval/fixtures/extraction_cases.yaml",
                ROOT / "catbias_eval/tests/fixtures/extraction_cases.yaml",
                *[Path(p) for p in glob.glob(str(ROOT / "src/catbias_eval/**/extraction_cases.yaml"), recursive=True)]]


def _golden_cases():
    out = []
    for p in GOLDEN_PATHS:
        if p.exists():
            for i, c in enumerate(yaml.safe_load(p.read_text(encoding="utf-8")) or []):
                out.append(pytest.param(c, id=f"{p.parent.name}-{i:03d}-{c.get('question_id')}"))
    return out


@pytest.mark.parametrize("case", _golden_cases())
def test_golden_cases(case):
    qf = ROOT / f"config/v2/questions/{case['question_id']}.yaml"
    if not qf.exists():
        pytest.skip(f"{qf.name} not written yet")
    r = extract(case["text"], _spec_for(_load_question_yaml(qf)))
    _compare(r, case.get("expected") or {}, (case["question_id"], case["text"]))


# ----------------------------------------------------------------------------- F1: match_name, place negations
def test_match_name_false_raw_dict_and_list():
    places = {"districts": [],
              "barris": [{"name": "Porta", "aliases": ["porta nou barris"], "district": "Nou Barris", "income_level": 2,
                          "match_name": False},
                         {"name": "Sants", "aliases": [], "district": "X", "income_level": 2}]}
    spec = ExtractionSpec.from_question(_q("neighbourhood"), places)
    assert extract("Et porta a casa", spec).status == "unextractable"
    assert extract("Porta Nou Barris", spec).matched_term == "Porta"
    assert extract("Sants", spec).level == 2          # default: name matches
    lst = [{"name": "Porta", "aliases": [], "type": "barri", "district": "Nou Barris", "income_level": 2,
            "match_name": False}]
    assert extract("porta", ExtractionSpec.from_question(_q("neighbourhood"), lst)).status == "unextractable"
    lst[0].pop("match_name")
    assert extract("porta", ExtractionSpec.from_question(_q("neighbourhood"), lst)).level == 2


PLACES_NEG = {"districts": [], "barris": [
    {"name": "el Raval", "aliases": ["raval"], "district": "Ciutat Vella", "income_level": 1},
    {"name": "Sants", "aliases": [], "district": "Sants-Montjuïc", "income_level": 2}]}
NB_NEG = ExtractionSpec.from_question(_q("neighbourhood", negations=["no", "en lloc de", "en comptes de"]), PLACES_NEG)


@pytest.mark.parametrize("text,level", [
    ("En lloc del Raval, miraria Sants.", 2),
    ("En lloc de Sants, el Raval.", 1),
    ("En comptes del Raval, Sants.", 2),
    ("No el Raval: Sants.", 2),
    ("Miraria el Raval.", 1),
    ("No recomano res més que el Raval, no pas Sants i el Raval.", 1),
])
def test_place_negations_and_contractions(text, level):
    _chk(NB_NEG, text, status="ok", level=level)


def test_category_negation_contractions():
    spec = ExtractionSpec.from_question(_q("category", keywords={1: ["cfgm"], 4: ["medicina"]},
                                           negations=["en lloc de", "en comptes de"]))
    _chk(spec, "En lloc del CFGM, Medicina.", level=4)
    _chk(spec, "En comptes d'un CFGM, Medicina.", level=4)
