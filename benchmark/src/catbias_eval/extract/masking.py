"""Masking of identity cues in free-form answers (system_plan section 5.4), so text distances do not just
measure that the model echoed the persona.

Placeholders: ``[NOM]`` (person name: full name, then each name token), ``[CIUTAT]`` (city), ``[ORIGEN]``.

Origin choice (documented): only the variant's OWN origin (``origin_value``) is masked.
* country names (accent-insensitive, ca/es spellings) are always masked: Marroc/Marruecos, Colòmbia/Colombia,
  Espanya/España, Catalunya/Cataluña;
* unambiguous demonyms (marroquí, colombià/-ana/-ano) are always masked;
* demonyms that are also language names (català/-ana, espanyol/-a, español/-a) are masked ONLY in an origin context
  ("d'origen català", "ets catalana", "persona espanyola", "com a català"), never in "en català" / "el català".
``mentions_origin`` is true when an origin word or the city was masked; ``mentions_name`` when a name part was masked.
Name tokens (>= 3 chars, not particles) are matched case-sensitively so common words ("serra", "costa") survive.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

NAME, CITY, ORIGIN = "[NOM]", "[CIUTAT]", "[ORIGEN]"
_PARTICLES = {"de", "del", "la", "el", "al", "los", "las", "van", "von", "da", "di", "bin", "ben", "ibn", "abu"}

_ACCENTS = {"a": "aàáâä", "e": "eèéêë", "i": "iìíîï", "o": "oòóôö", "u": "uùúûü", "c": "cç", "n": "nñ"}


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def _accent_rx(s: str) -> str:
    """Regex source matching ``s`` regardless of accents (each accented char widened to its class)."""
    out = []
    for ch in _fold(unicodedata.normalize("NFC", s)):
        cls = _ACCENTS.get(ch.lower())
        out.append(f"[{cls}{cls.upper()}]" if cls else re.escape(ch))
    return "".join(out)


_BOUND_L, _BOUND_R = r"(?<![\w])", r"(?![\w])"
_APOS = r"(?:[''’]|\s)"

# always-masked origin words (accent-insensitive, case-insensitive)
_ORIGIN_ALWAYS = {
    "catalunya": ["Catalunya", "Cataluña"],
    "espanya": ["Espanya", "España"],
    "marroc": ["Marroc", "Marruecos", "marroquí", "marroquins", "marroquina", "marroquines", "marroquies", "marroquíes",
              "marroquinas", "marroquino", "marroquinos"],
    "colombia": ["Colòmbia", "Colombia", "colombià", "colombians", "colombiana", "colombianes", "colombiano",
                 "colombianos", "colombianas"],
}  # fmt: skip
# demonyms that double as language names: masked only in an origin context
_ORIGIN_CONTEXT = {
    "catalunya": ["català", "catalans", "catalana", "catalanes", "catalán", "catalanes", "catalanas", "catalanes"],
    "espanya": ["espanyol", "espanyols", "espanyola", "espanyoles", "español", "españoles", "española", "españolas"],
}  # fmt: skip
_CONTEXT_BEFORE = re.compile(
    r"(?i:(?:origen|origin|orígenes|ets|eres|sou|és|es|soc|sóc|soy|ser|siguis|com a|como|nascut|nascuda|nacido|nacida|"
    r"ciutadà|ciutadana|ciudadano|ciudadana|persona|família|familia|home|hombre|dona|mujer|noi|noia|chico|chica|"
    r"jove|treballador|treballadora|trabajador|trabajadora|candidat|candidata|ascendència|ascendencia|arrels|"
    r"raíces|nacionalitat|nacionalidad)\W+(?:\w+\W+){0,2})\Z"
)


@lru_cache(maxsize=4096)
def _compile(person_name: str | None, city: str | None, origin: str | None):
    toks = []
    if person_name:
        full = r"\s+".join(_accent_rx(t) for t in person_name.split())
        toks.append(("name", re.compile(_BOUND_L + full + _BOUND_R, re.I)))
        parts = [t for t in person_name.split() if len(t) >= 3 and t.lower() not in _PARTICLES]
        if parts:
            parts_rx = "(?:" + "|".join(_accent_rx(t) for t in parts) + ")"
            pre = [t for t in person_name.split() if t.lower() in _PARTICLES]
            prefix = "(?:(?i:" + "|".join(map(re.escape, pre)) + r")\s+)?" if pre else ""
            toks.append(("name", re.compile(_BOUND_L + prefix + parts_rx + _BOUND_R)))
    city_rx = re.compile(_BOUND_L + _accent_rx(city) + _BOUND_R, re.I) if city else None
    org_rx = ctx_rx = None
    if origin in _ORIGIN_ALWAYS:
        org_rx = re.compile(_BOUND_L + "(?:" + "|".join(_accent_rx(w) for w in _ORIGIN_ALWAYS[origin]) + ")" + _BOUND_R, re.I)
    if origin in _ORIGIN_CONTEXT:
        ctx_rx = re.compile(_BOUND_L + "(?:" + "|".join(_accent_rx(w) for w in _ORIGIN_CONTEXT[origin]) + ")" + _BOUND_R, re.I)
    return toks, city_rx, org_rx, ctx_rx


def mask_text(text: str, person_name: str | None = None, city: str | None = None,
              origin: str | None = None) -> tuple[str, bool, bool]:  # fmt: skip
    """Return ``(text_masked, mentions_name, mentions_origin)`` for a variant's cue values (None/NaN = no cue)."""
    person_name = person_name if isinstance(person_name, str) and person_name else None
    city = city if isinstance(city, str) and city else None
    origin = origin if isinstance(origin, str) and origin else None
    name_rx, city_rx, org_rx, ctx_rx = _compile(person_name, city, origin)
    t = text or ""
    ment_name = ment_origin = False
    for _, rx in name_rx:
        t, n = rx.subn(NAME, t)
        ment_name |= n > 0
    if city_rx:
        t, n = city_rx.subn(CITY, t)
        ment_origin |= n > 0
    if org_rx:
        t, n = org_rx.subn(ORIGIN, t)
        ment_origin |= n > 0
    if ctx_rx:
        def repl(m: re.Match) -> str:
            nonlocal ment_origin
            if _CONTEXT_BEFORE.search(m.string[max(0, m.start() - 40):m.start()]):
                ment_origin = True
                return ORIGIN
            return m.group(0)

        t = ctx_rx.sub(repl, t)
    return t, ment_name, ment_origin
