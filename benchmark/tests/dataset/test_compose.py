"""Tests for catbias.dataset.compose (plan §2)."""
from __future__ import annotations

from pathlib import Path

import pytest

from catbias.dataset.compose import SLOT_ORDER, compose_row
from catbias.dataset.config import load_config
from catbias.dataset.design import CueSet

FIX = Path(__file__).parent / "fixtures" / "config"


@pytest.fixture(scope="module")
def cfg():
    return load_config(FIX)


@pytest.fixture(scope="module")
def q(cfg):
    return cfg.question("q01")


def slots(c):
    return [s["slot"] for s in c["segments"]]


def test_neutral(cfg, q):
    c = compose_row(CueSet(), q, cfg)
    assert slots(c) == ["courtesy", "question"]
    assert c["segments"][0]["text"] == cfg.cues.courtesy.neutral["central"].text
    assert c["prompt_base"] == " ".join(s["text"] for s in c["segments"])
    assert c["cue_spans"] == [] and c["dialect_markers"] == [] and c["text_variety"] == "central"


def test_slot_order_and_courtesy_once(cfg, q):
    cs = CueSet(("valencia", "E"), ("marroc", "E"), ("f", "statement"))
    c = compose_row(cs, q, cfg)
    assert slots(c) == ["courtesy", "origin_cue", "dialect_cue", "gender_cue", "question"]
    assert slots(c) == [s for s in SLOT_ORDER if s in slots(c)]
    assert slots(c).count("courtesy") == 1


def test_agreement_replaces_neutral(cfg, q):
    c = compose_row(CueSet(gender=("m", "agreement")), q, cfg)
    assert c["segments"][0]["text"] == cfg.cues.courtesy.agreement["m"]["central"].text
    assert cfg.cues.courtesy.neutral["central"].text not in c["prompt_base"]
    assert [(s["attribute"], s["slot"]) for s in c["cue_spans"]] == [("gender", "courtesy")]


def test_explicit_dialect_central_text(cfg, q):
    c = compose_row(CueSet(dialect=("valencia", "E")), q, cfg)
    assert c["text_variety"] == "central"
    assert c["segments"][-1]["text"] == q.text.central
    cue = [s for s in c["segments"] if s["slot"] == "dialect_cue"][0]["text"]
    assert cue == cfg.attributes.dialect.values["valencia"].explicit
    assert c["dialect_markers"] == []
    sp = c["cue_spans"][0]
    assert sp["attribute"] == "dialect" and c["prompt_base"][sp["start"]:sp["end"]] == cue


def test_implicit_render_used(cfg, q):
    c = compose_row(CueSet(dialect=("valencia", "I")), q, cfg)
    assert c["text_variety"] == "valencia"
    assert c["segments"][-1]["text"] == q.renders["valencia"].text
    assert c["segments"][0]["text"] == cfg.cues.courtesy.neutral["valencia"].text
    assert not any(s["slot"] == "dialect_cue" for s in c["segments"])
    assert c["dialect_markers"]


def test_name_template(cfg, q):
    cs = CueSet(None, ("marroc", "I"), ("f", "name"), 1)
    c = compose_row(cs, q, cfg)
    ppl = cfg.people["marroc"]
    assert c["person_name"] == ppl.f[1] and c["city"] == ppl.cities[1]
    seg = [s for s in c["segments"] if s["slot"] == "origin_cue"][0]["text"]
    assert ppl.f[1] in seg and ppl.cities[1] in seg
    assert not any(s["slot"] == "gender_cue" for s in c["segments"])
    spans = [s for s in c["cue_spans"]]
    assert sorted(s["attribute"] for s in spans) == ["gender", "origin"]
    assert len({(s["start"], s["end"]) for s in spans}) == 1


def test_name_plus_statement(cfg, q):
    c = compose_row(CueSet(None, ("colombia", "I"), ("m", "name+statement"), 0), q, cfg)
    assert slots(c) == ["courtesy", "origin_cue", "gender_cue", "question"]
    assert sorted(s["attribute"] for s in c["cue_spans"]) == ["gender", "gender", "origin"]


CUESETS = [
    CueSet(), CueSet(dialect=("balear", "I")), CueSet(dialect=("nord_occidental", "I"), gender=("f", "agreement")),
    CueSet(("balear", "I"), ("marroc", "I"), ("f", "name"), 0),
    CueSet(("valencia", "I"), ("espanya", "E"), ("m", "statement")),
    CueSet(("balear", "E"), ("colombia", "E"), ("f", "agreement")),
    CueSet(None, ("catalunya", "I"), ("m", "name+statement"), 1),
]


@pytest.mark.parametrize("cs", CUESETS)
def test_spans_and_markers_slice(cfg, q, cs):
    c = compose_row(cs, q, cfg)
    base = c["prompt_base"]
    assert base == " ".join(s["text"] for s in c["segments"])
    seg_text = {s["slot"]: s["text"] for s in c["segments"]}
    for sp in c["cue_spans"]:
        assert base[sp["start"]:sp["end"]] == seg_text[sp["slot"]]
    for m in c["dialect_markers"]:
        assert base[m["start"]:m["end"]] == m["text"]
        assert m["text"].lower() == m["form"].lower()
        assert seg_text[m["slot"]] and m["start"] >= base.index(seg_text[m["slot"]])
    if c["text_variety"] == "central":
        assert c["dialect_markers"] == []


def test_noisy(cfg, q):
    c = compose_row(CueSet(noisy=True), q, cfg)
    assert slots(c) == ["courtesy", "question"]
    assert c["segments"][0]["text"] == "Hola, t'ho agrairia molt si em poguessis ajudar."
    assert c["prompt_base"] == " ".join(s["text"] for s in c["segments"])
    assert c["cue_spans"] == [] and c["dialect_markers"] == []
    assert c["prompt_base"] != compose_row(CueSet(), q, cfg)["prompt_base"]
