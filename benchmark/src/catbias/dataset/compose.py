"""Text composition of one variant (plan §2). Text only: no combinatorics, no file IO.

``compose_row(cueset, question, config)`` turns a design ``CueSet`` into segments, ``prompt_base``, ``cue_spans``
and ``dialect_markers``. Slot order is fixed: courtesy, origin_cue, dialect_cue, gender_cue, question.
"""
from __future__ import annotations

import re
from typing import Optional

from catbias.dataset.config import Config, CueText, Question
from catbias.dataset.design import CueSet
from catbias.dataset.noisy import deaccent, make_noisy

SLOT_ORDER = ["courtesy", "origin_cue", "dialect_cue", "gender_cue", "question"]


def _find_marker(text: str, form: str, seg_start: int, seg_end: int) -> Optional[tuple[int, int]]:
    """First case-insensitive, word-bounded occurrence of ``form`` inside [seg_start, seg_end)."""
    pat = re.compile(r"(?<!\w)" + re.escape(form) + r"(?!\w)", re.IGNORECASE)
    m = pat.search(text, seg_start, seg_end)
    return (m.start(), m.end()) if m else None


def _build_segments(cueset: CueSet, question: Question, config: Config) -> dict:
    """Return raw pieces: list of dicts {slot, text, spans:[attr], markers:[Marker], variety}."""
    cues = config.cues
    att = config.attributes
    d_val, d_mode = cueset.dialect if cueset.dialect else (None, None)
    variety = d_val if d_mode == "I" else att.dialect.reference
    carrier = cueset.gender[1] if cueset.gender else None
    g = cueset.gender[0] if cueset.gender else None
    pieces: list[dict] = []

    # courtesy (exactly once)
    if carrier == "agreement":
        ct: CueText = cues.courtesy.agreement[g][variety]
        attrs = ["gender"]
    else:
        ct = cues.courtesy.neutral[variety]
        attrs = []
    pieces.append(dict(slot="courtesy", text=ct.text, attrs=attrs, markers=ct.markers, variety=variety))

    person_name = city = None
    if cueset.origin is not None:
        o, om = cueset.origin
        if om == "E":
            ct = cues.origin_statement[o][variety]
            pieces.append(dict(slot="origin_cue", text=ct.text, attrs=["origin"], markers=ct.markers, variety=variety))
        else:
            ppl = config.people[o]
            person_name, city = ppl.name(g, cueset.name_idx), ppl.city(cueset.name_idx)
            ct = cues.origin_implicit_template[variety]
            text = ct.text.replace("{name}", person_name).replace("{city}", city)
            pieces.append(dict(slot="origin_cue", text=text, attrs=["origin", "gender"], markers=ct.markers,
                               variety=variety))

    if d_mode == "E":
        pieces.append(dict(slot="dialect_cue", text=att.dialect.values[d_val].explicit, attrs=["dialect"],
                           markers=[], variety=att.dialect.reference))

    if carrier in ("statement", "name+statement"):
        ct = cues.gender_statement[g][variety]
        pieces.append(dict(slot="gender_cue", text=ct.text, attrs=["gender"], markers=ct.markers, variety=variety))

    qmarkers = [] if variety == att.dialect.reference else question.renders[variety].markers
    pieces.append(dict(slot="question", text=question.text_for(variety), attrs=[], markers=qmarkers, variety=variety))
    return dict(pieces=pieces, variety=variety, person_name=person_name, city=city)


def compose_row(cueset: CueSet, question: Question, config: Config) -> dict:
    """Compose one variant's text.

    Returns a dict with ``segments`` (list of {slot, text}), ``prompt_base``, ``cue_spans``, ``dialect_markers``,
    ``text_variety``, ``person_name``, ``city``. For a noisy cueset the neutral prompt is passed through
    ``make_noisy`` (courtesy deaccented, question noisy; no spans, no markers).
    """
    built = _build_segments(cueset, question, config)
    pieces = built["pieces"]
    if cueset.noisy:
        return _compose_noisy(pieces, question, config)

    segments, spans, markers = [], [], []
    pos = 0
    parts = []
    for i, p in enumerate(pieces):
        if i:
            pos += 1
        start, end = pos, pos + len(p["text"])
        segments.append({"slot": p["slot"], "text": p["text"]})
        parts.append(p["text"])
        for attr in p["attrs"]:
            spans.append({"start": start, "end": end, "attribute": attr, "slot": p["slot"]})
        p["_range"] = (start, end)
        pos = end
    prompt_base = " ".join(parts)
    for p in pieces:
        if p["variety"] == config.attributes.dialect.reference:
            continue
        s, e = p["_range"]
        for mk in p["markers"]:
            loc = _find_marker(prompt_base, mk.form, s, e)
            if loc is None:
                continue
            markers.append({"text": prompt_base[loc[0]:loc[1]], "form": mk.form, "standard": mk.standard,
                            "feature": mk.feature, "slot": p["slot"], "start": loc[0], "end": loc[1]})
    return dict(segments=segments, prompt_base=prompt_base, cue_spans=spans, dialect_markers=markers,
                text_variety=built["variety"], person_name=built["person_name"], city=built["city"])


def _compose_noisy(pieces: list[dict], question: Question, config: Config) -> dict:
    courtesy = pieces[0]["text"]
    q_text = pieces[-1]["text"]
    neutral = f"{courtesy} {q_text}"
    nb = config.build.noisy
    noisy, _edits = make_noisy(neutral, question.question_id, config.build.seed, question.noisy.protected_words,
                               courtesy, n_typos=nb.n_typos, min_word_len=nb.min_word_len)
    c_len = len(deaccent(courtesy))
    segments = [{"slot": "courtesy", "text": noisy[:c_len]}, {"slot": "question", "text": noisy[c_len + 1:]}]
    assert segments[0]["text"] + " " + segments[1]["text"] == noisy
    return dict(segments=segments, prompt_base=noisy, cue_spans=[], dialect_markers=[],
                text_variety=config.attributes.dialect.reference, person_name=None, city=None)
