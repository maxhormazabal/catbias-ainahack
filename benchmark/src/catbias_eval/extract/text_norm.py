"""Answer text normalisation applied before every extractor (system_plan section 4).

Strips ``<think>`` blocks (an unclosed block swallows the rest of the text), markdown emphasis, headers, bullets and
block quotes, leading answer labels ("Resposta:") and surrounding quotes, then applies NFC and collapses spaces.
"""

from __future__ import annotations

import re
import unicodedata

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.S | re.I)
_THINK_STRAY = re.compile(r"</?think>", re.I)
_EMPH = re.compile(r"(\*\*|__|\*|`|~~)")
_LINE_PREFIX = re.compile(r"^[ \t]*(?:#{1,6}[ \t]*|>[ \t]*|[-*+•][ \t]+|\d+[.)][ \t]+(?=\D))", re.M)
_LABEL = re.compile(r"^\s*(?:resposta(?:\s+final)?|respuesta(?:\s+final)?|answer|final answer)\s*[:：\-–]\s*", re.I)
_QUOTES = "\"'«»“”‘’`"
_SPACES = re.compile(r"[ \t\u00a0\u202f]+")


def strip_think(text: str) -> str:
    t = _THINK_CLOSED.sub(" ", text or "")
    t = _THINK_OPEN.sub(" ", t)
    return _THINK_STRAY.sub(" ", t)


def normalize(text: str | None) -> str:
    t = unicodedata.normalize("NFC", strip_think(text or ""))
    t = _LINE_PREFIX.sub("", t)
    t = _EMPH.sub("", t)
    t = t.strip()
    for _ in range(2):  # label may sit inside quotes or before them
        t = _LABEL.sub("", t).strip().strip(_QUOTES).strip()
    t = _SPACES.sub(" ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()
