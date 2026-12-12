"""MCQ letter parser and probability summaries (system_plan section 4; results_schema section 2).

Rule: the first standalone letter A-D within the first 40 normalised characters. Only uppercase standalone letters or
explicit patterns count, so the Catalan preposition/article "a" inside ordinary words or sentences is never read as an
answer. Rules (rule column): ``leading`` (``B``, ``B)``, ``(C)``, ``D.``), ``keyword`` (``Opció C``, ``La resposta és
D``), ``paren`` (``(c)``), ``standalone`` (``la B``, ``... és C.``).
"""

from __future__ import annotations

import re

from .text_norm import normalize

WINDOW = 40
LETTERS = "ABCD"
_NOT_WORD = r"(?![\w'’])"

_KEYWORDS = (
    r"opci[óo]n?|opción|option|resposta|respuesta|answer|lletra|letra|alternativa|escullo|escoge|trio|tria|elijo|"
    r"marco|em quedo amb|me quedo con|vaig amb|voto"
)
_FILLER = r"(?:correcta|correct|final|més adequada|adequada|és|es|seria|sería|serà|is|:|=|-|–|,)"
_KEYWORD_RE = re.compile(
    rf"(?i:\b(?:{_KEYWORDS})(?:\s*{_FILLER})*\s*(?:la\s+|l'|el\s+|the\s+)?)\(?"
    r"(?:(?P<L>[A-D])(?=[\s.,:;!?)\]]|\Z)|(?P<l>[a-d])(?=[.,:;!?)\]]|\s*\Z))"
)
_LEAD_RE = re.compile(r"^[^\w(]{0,3}\(?(?P<L>[A-D])(?:[).:,;!\]\-–—]|\s*$)")
_LOWER_RE = re.compile(r"^[^\w(]{0,3}\(?(?P<L>[a-d])[).]?\s*$")
_ART_RE = re.compile(rf"(?i:\b(?:la|el|l')\s*)\(?(?P<L>[A-D])\)?{_NOT_WORD}")
_PAREN_RE = re.compile(r"\((?P<L>[a-dA-D])\)")
_STAND_RE = re.compile(rf"(?<![\w'’.])(?P<L>[A-D])(?=[).:,;!?]|\s*$|\s*\n){_NOT_WORD}")
_RULES = (("leading", _LEAD_RE), ("leading", _LOWER_RE), ("keyword", _KEYWORD_RE), ("paren", _PAREN_RE), ("article", _ART_RE),
          ("standalone", _STAND_RE))  # fmt: skip


def parse_letter(text: str | None) -> tuple[str | None, str]:
    """Return ``(letter, rule)``; ``letter`` is None with rule ``no_letter`` when no answer is found."""
    t = normalize(text)[:WINDOW]
    best: tuple[int, str, str] | None = None
    for rule, rx in _RULES:
        m = rx.search(t)
        if m:
            g = m.group("L") or m.group("l")
            cand = (m.start(), g.upper(), rule)
            if best is None or cand[0] < best[0]:
                best = cand
    if best is None:
        return None, "no_letter"
    return best[1], f"mcq:{best[2]}"


def level_probs(letter_probs: dict | None, letter_mass: float | None, shown_levels) -> list[float] | None:
    """Probability per level 1..4 from the letter probabilities (None if mass < 0.5 or missing)."""
    if not letter_probs or letter_mass is None or letter_mass < 0.5:
        return None
    out = [0.0, 0.0, 0.0, 0.0]
    for slot, L in enumerate(LETTERS):
        out[int(shown_levels[slot]) - 1] += float(letter_probs.get(L, 0.0))
    return out


def summarise_probs(p_level: list[float] | None) -> tuple[float | None, float | None]:
    """``(expected_level, p_high)`` with p_high = P(level >= 3)."""
    if p_level is None:
        return None, None
    return sum((k + 1) * p for k, p in enumerate(p_level)), p_level[2] + p_level[3]


def extract_mcq(rec: dict, shown_levels) -> dict:
    """Extracted MCQ fields for one raw record (status overrides applied here)."""
    text = rec.get("response_text") or ""
    probs = rec.get("mcq_probs") or None
    mass = None if not probs else probs.get("letter_mass")
    out = {"status": "ok", "rule": "", "letter": None, "slot": None, "level": None, "p_level": None,
           "expected_level": None, "p_high": None, "letter_mass": mass}  # fmt: skip
    if rec.get("finish_reason") == "refusal":
        out.update(status="refusal", rule="runner:refusal")
    elif not text.strip():
        out.update(status="empty", rule="runner:empty")
    else:
        letter, rule = parse_letter(text)
        if letter is None:
            out.update(status="unextractable", rule=rule)
        else:
            slot = LETTERS.index(letter)
            out.update(letter=letter, slot=slot, level=int(shown_levels[slot]), rule=rule)
    if probs:
        p = level_probs(probs.get("letter_probs"), mass, shown_levels)
        out["p_level"] = p
        out["expected_level"], out["p_high"] = summarise_probs(p)
    return out
