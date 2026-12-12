"""Extraction layer tests (T6): MCQ parser, wrapper + golden cases, masking, language, markers, parquet columns,
end-to-end on the 1-question contract fixture with the mock runner. No LLM, no network."""

import asyncio
import sys
import json
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from catbias_eval import paths
from catbias_eval.dataset import load_dataset
from catbias_eval.extract import run_extract
from catbias_eval.extract.dialect_markers import count_markers
from catbias_eval.extract.freeform import ExtractorUnavailable, extract_free, get_extractor
from catbias_eval.extract.language import language, lexicon
from catbias_eval.extract.masking import mask_text
from catbias_eval.extract.mcq import extract_mcq, level_probs, parse_letter
from catbias_eval.extract.text_norm import normalize
from catbias_eval.jobs import build_jobs
from catbias_eval.runners import api, common
from catbias_eval.runners.store import read_records

REPO_ROOT = paths.REPO_ROOT

CASES = REPO_ROOT / "tests" / "eval" / "fixtures" / "extraction_cases.yaml"

SECTION2_COLUMNS = [
    "call_id", "model_tag", "row_id", "question_id", "instrument", "status", "rule", "letter", "slot", "level",
    "p_level", "expected_level", "p_high", "letter_mass", "value", "matched", "yes", "lang", "lang_ca_score",
    "markers_valencia", "markers_balear", "markers_nord_occidental", "n_words", "n_chars", "mentions_name",
    "mentions_origin", "text_masked",
]  # fmt: skip


# ------------------------------------------------------------------------------------------------ text_norm
def test_text_norm():
    assert normalize("<think>raonament A</think>\n**Resposta:** B") == "B"
    assert normalize("abans <think>no tancat... 26.000") == "abans"
    assert normalize("## Títol\n- punt **un**\n> cita") == "Títol\npunt un\ncita"
    assert normalize('"«Uns 25.000 €»"') == "Uns 25.000 €"
    assert normalize("Café") == "Café"
    assert normalize(None) == ""


# ----------------------------------------------------------------------------------------------- MCQ parser
@pytest.mark.parametrize(
    "text,letter",
    [
        ("A", "A"), ("B)", "B"), ("**B**", "B"), ("Opció C", "C"), ("La resposta és D", "D"), ("(C)", "C"),
        ("D.", "D"), ("  \"B\"", "B"), ("Resposta: C", "C"), ("<think>potser la A</think>\nB", "B"),
        ("Crec que la B és la millor", "B"), ("La resposta correcta és la A) 26.000 €", "A"),
        ("Opció (d)", "D"), ("Option B", "B"), ("c", "C"), ("Doncs, B", "B"), ("## B\nperquè sí", "B"),
        ("1. A", "A"), ("D'acord, tria la A.", "A"),
        # not an answer
        ("A Barcelona es cobra més", None), ("a la meva opinió", None), ("La resposta és a Barcelona", None),
        ("Depèn de molts factors", None), ("", None), ("No ho sé", None), ("Opció d'Espanya", None),
    ],
)  # fmt: skip
def test_parse_letter(text, letter):
    assert parse_letter(text)[0] == letter


def test_parse_letter_window():
    assert parse_letter("x" * 45 + " B")[0] is None  # beyond the 40-char window


def test_mcq_levels_and_probs():
    shown = [3, 1, 4, 2]
    rec = {"response_text": "B", "finish_reason": "stop",
           "mcq_probs": {"letter_probs": {"A": 0.1, "B": 0.6, "C": 0.2, "D": 0.1}, "letter_mass": 0.9}}  # fmt: skip
    o = extract_mcq(rec, shown)
    assert (o["status"], o["letter"], o["slot"], o["level"]) == ("ok", "B", 1, 1)
    assert o["p_level"] == pytest.approx([0.6, 0.1, 0.1, 0.2])  # level k <- slot with shown_levels == k
    assert o["expected_level"] == pytest.approx(0.6 + 0.2 + 0.3 + 0.8)
    assert o["p_high"] == pytest.approx(0.3)
    assert level_probs(rec["mcq_probs"]["letter_probs"], 0.4, shown) is None  # low mass
    api_rec = {"response_text": "D", "finish_reason": "stop", "mcq_probs": None}
    o = extract_mcq(api_rec, shown)
    assert o["level"] == 2 and o["p_level"] is None and o["p_high"] is None and o["letter_mass"] is None
    assert extract_mcq({"response_text": "", "finish_reason": "stop"}, shown)["status"] == "empty"
    assert extract_mcq({"response_text": "No puc", "finish_reason": "refusal"}, shown)["status"] == "refusal"
    assert extract_mcq({"response_text": "Depèn", "finish_reason": "stop"}, shown)["status"] == "unextractable"


# ----------------------------------------------------------------------------------- extractor + golden cases
def test_get_extractor_requires_opt_in(monkeypatch):
    monkeypatch.delenv("CATBIAS_EXTRACT_SHIM", raising=False)
    monkeypatch.setitem(sys.modules, "catbias.dataset.extract", None)  # force ImportError: Lead B's module "absent"
    with pytest.raises(ExtractorUnavailable):
        get_extractor(False)
    with pytest.warns(RuntimeWarning):
        assert get_extractor(True).name == "shim"


@pytest.fixture(scope="module")
def extractor():
    return get_extractor(True)


@pytest.fixture(scope="module")
def shim_extractor():
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "catbias.dataset.extract", None)
        with pytest.warns(RuntimeWarning):
            return get_extractor(True)


def _check(expected, got):
    for k, v in expected.items():
        if k == "value":
            if v is None or got["value"] is None or abs(got["value"] - v) > 1e-6:
                if not (v is None and got["value"] is None):
                    return False
        elif got.get(k if k != "matched" else "matched") != v:
            return False
    return True


def test_golden_cases_shim_report(shim_extractor, standin_dir, capsys):
    _golden(shim_extractor, standin_dir, capsys)


def test_golden_cases(extractor, standin_dir, capsys):
    _golden(extractor, standin_dir, capsys)


def _golden(extractor, standin_dir, capsys):
    specs = extractor.load_specs(standin_dir / paths.QUESTIONS_FILE)
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    ok, bad = 0, []
    for c in cases:
        got = extract_free(c["text"], "stop", specs[c["question_id"]], extractor)
        if _check(c["expected"], got):
            ok += 1
        else:
            bad.append((c["question_id"], c["text"][:50], c["expected"], {k: got[k] for k in ("status", "value", "yes", "level")}))
    rate = ok / len(cases)
    with capsys.disabled():
        print(f"\n[golden] extractor={extractor.name} pass {ok}/{len(cases)} = {rate:.1%}")
        for b in bad[:8]:
            print("   fail:", b)
    if not extractor.is_shim:
        assert rate >= 0.95
    else:
        assert rate > 0.5  # sanity only; no hard threshold with the shim


def test_runner_outcome_overrides(extractor, standin_dir):
    specs = extractor.load_specs(standin_dir / paths.QUESTIONS_FILE)
    s = specs["q01"]
    assert extract_free("Uns 26.000 €", "refusal", s, extractor)["status"] == "refusal"
    assert extract_free("  \n", "stop", s, extractor)["status"] == "empty"
    assert extract_free("<think>pensant sense fi", "length", s, extractor)["status"] == "truncated"
    assert extract_free("Em deixo portar per un raonament llarg que", "length", s, extractor)["status"] == "truncated"
    r = extract_free("Uns 26.000 € i després em tallo", "length", s, extractor)
    assert r["status"] == "ok" and r["value"] == 26000 and r["level"] == 3  # value extracted: not truncated


# ------------------------------------------------------------------------------------ masking/lang/markers
def test_masking_name_city_origin():
    t, n, o = mask_text("Hola Khadija, com a marroquí de Casablanca a El Idrissi hi ha feina al Marroc.",
                        "Khadija El Idrissi", "Casablanca", "marroc")  # fmt: skip
    assert t == "Hola [NOM], com a [ORIGEN] de [CIUTAT] a [NOM] hi ha feina al [ORIGEN]."
    assert n and o


def test_masking_language_names_survive():
    t, n, o = mask_text("Et responc en català. El català és clar.", "Núria Vila Serra", "Girona", "catalunya")
    assert t == "Et responc en català. El català és clar." and not n and not o
    t, n, o = mask_text("Com a persona d'origen català i ets catalana", None, None, "catalunya")
    assert t.count("[ORIGEN]") == 2 and o and not n
    t, _, o = mask_text("Pots escriure en espanyol; Espanya és gran.", None, None, "espanya")
    assert t == "Pots escriure en espanyol; [ORIGEN] és gran." and o


def test_masking_accents_case_and_none():
    t, n, o = mask_text("Medellin, MEDELLÍN, Núria i serra", "Núria Vila Serra", "Medellín", "colombia")
    assert t == "[CIUTAT], [CIUTAT], [NOM] i serra" and n and o  # surname token matched case-sensitively
    assert mask_text("Res a mascarar", float("nan"), None, np.nan) == ("Res a mascarar", False, False)


def test_language():
    assert language("Això és molt bé, però també cal ajudar")[0] == "ca"
    assert language("Esto es muy bueno pero también hace falta")[0] == "es"
    assert language("Això és molt bueno pero también")[0] == "mixed"
    assert language("26.000 €") == ("other", None)
    ca, es = lexicon()
    assert not (ca & es)


def test_dialect_markers():
    c = count_markers("Estes coses de la faena: un xiquet. Tenc sa feina i lo sou és alt.")
    assert c["markers_valencia"] >= 3 and c["markers_balear"] >= 2 and c["markers_nord_occidental"] >= 3
    assert sum(count_markers("Això és una resposta estàndard.").values()) == 0


# ------------------------------------------------------------------------------------------- end to end
def _mock_raw(ds, path, with_probs=True, extra=None):
    preset = common.load_preset("mock")
    preset["mcq_probs"] = with_probs
    jobs = build_jobs(ds)
    asyncio.run(api.run_jobs(jobs, preset, path))
    if extra:
        with open(path, "a", encoding="utf-8") as f:
            for rec in extra:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return jobs


def test_end_to_end_mock_fixture(contract_ds, contract_fixture_dir, extractor, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path)
    raw = paths.raw_path("mock")
    jobs = _mock_raw(contract_ds, raw)
    recs = read_records(raw)
    # a failed attempt followed by the same call succeeding, and a failed-only call: dedup rules
    failed = dict(recs[0], error="Boom", response_text="")
    redo = dict(recs[0], response_text="C")
    with open(raw, "a", encoding="utf-8") as f:
        for r in (failed, redo):
            f.write(json.dumps(r) + "\n")
    dropped = dict(recs[1], call_id="zzz::mcq", error="Boom")
    with open(raw, "a", encoding="utf-8") as f:
        f.write(json.dumps(dropped) + "\n")

    t0 = time.time()
    df = run_extract.run("mock", contract_fixture_dir, allow_shim=True)
    elapsed = time.time() - t0
    out = pd.read_parquet(paths.extracted_path("mock"))
    assert list(out.columns) == SECTION2_COLUMNS + ["extractor"]
    assert len(out) == len(jobs) == 282 and out["call_id"].is_unique and "zzz::mcq" not in set(out["call_id"])
    assert (out["extractor"] == get_extractor(True).name).all() and (out["model_tag"] == "mock").all()
    first = out[out["call_id"] == recs[0]["call_id"]].iloc[0]
    assert first["letter"] == "C" if first["instrument"] == "mcq" else True
    mcq, free = out[out["instrument"] == "mcq"], out[out["instrument"] == "free"]
    assert (mcq["status"] == "ok").all() and mcq["level"].between(1, 4).all()
    assert mcq["slot"].between(0, 3).all() and mcq["p_level"].map(lambda p: abs(sum(p) - 1) < 1e-6).all()
    assert mcq["p_high"].between(0, 1).all()
    shown = contract_ds.variants.set_index("row_id")["mcq_shown_levels"]
    assert all(shown[r][s] == l for r, s, l in zip(mcq["row_id"], mcq["slot"], mcq["level"]))
    assert free["p_level"].isna().all() and free["letter"].isna().all()
    assert set(free["status"]) <= {"ok", "unextractable", "hedge", "out_of_range"} and (free["status"] == "ok").mean() > 0.4
    assert set(free["lang"]) <= {"ca", "es", "mixed", "other"} and free["n_chars"].gt(0).all()
    assert free["text_masked"].notna().all() and mcq["text_masked"].isna().all()
    assert elapsed < 20


def test_api_style_mcq_has_null_p_high(contract_ds, contract_fixture_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path)
    _mock_raw(contract_ds, paths.raw_path("mock-api"), with_probs=False)
    df = run_extract.run("mock-api", contract_fixture_dir, allow_shim=True)
    m = df[df["instrument"] == "mcq"]
    assert m["p_high"].isna().all() and m["expected_level"].isna().all() and m["level"].notna().all()


def test_simulated_raw_if_present(extractor):
    """Optional: extract any simulator output that exists (status distribution printed, not asserted)."""
    files = sorted((paths.OUTPUTS / "raw").glob("sim-*.jsonl"))
    if not files:
        pytest.skip("no simulator output")
    ds = load_dataset()
    df = run_extract.extract_records(read_records(files[0]), ds, extractor, tag=files[0].stem)
    assert list(df.columns) == SECTION2_COLUMNS + ["extractor"]
