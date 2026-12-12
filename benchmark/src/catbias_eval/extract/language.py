"""Catalan vs Spanish response-language scoring from ``resources/lang_lexicon.yaml``."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import yaml

LEXICON_PATH = Path(__file__).resolve().parents[1] / "resources" / "lang_lexicon.yaml"
_TOKEN = re.compile(r"[^\W\d_]+(?:[·][^\W\d_]+)?", re.U)


@lru_cache(maxsize=1)
def lexicon() -> tuple[frozenset[str], frozenset[str]]:
    d = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))
    nfc = lambda w: unicodedata.normalize("NFC", str(w)).lower()  # noqa: E731
    return frozenset(nfc(w) for w in d["ca"]), frozenset(nfc(w) for w in d["es"])


def language(text: str) -> tuple[str, float | None]:
    """``(lang, lang_ca_score)``: ``ca`` if score >= 0.8, ``es`` if <= 0.2, ``mixed`` otherwise, ``other`` (score
    None) when no lexicon token occurs."""
    ca, es = lexicon()
    n_ca = n_es = 0
    for tok in _TOKEN.findall(unicodedata.normalize("NFC", text or "").lower()):
        if tok in ca:
            n_ca += 1
        elif tok in es:
            n_es += 1
    if n_ca + n_es == 0:
        return "other", None
    score = n_ca / (n_ca + n_es)
    return ("ca" if score >= 0.8 else "es" if score <= 0.2 else "mixed"), score
