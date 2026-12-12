"""Lexical text distances: in-house chrF and content-word Jaccard.

chrF follows Popovic (2015) / sacrebleu defaults: character n-grams of order 1..6 on the text with
all whitespace removed, precision and recall averaged over n-gram orders, F-beta with beta=2.
Scores are on a 0-100 scale like sacrebleu; distances are in [0, 1].
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np

PLACEHOLDERS = ("[NOM]", "[CIUTAT]", "[ORIGEN]")

_CA_STOP = """a al als amb ans aquell aquella aquelles aquells aquest aquesta aquestes aquests aquí així i o ni però
perquè per què que com quan on ell ella ells elles jo tu nosaltres vosaltres vostè vostès em et es se ens us li els les
la el l' lo un una uns unes de del dels d' en na no ho hi ha han he has hem heu era eren és són està estan ser estar
haver va van vaig vas vam vau molt molta molts moltes més menys també tot tota tots totes seu seva seus seves meu meva
meus meves teu teva ja si sí només fins sobre entre sense sota cap altre altra altres mateix mateixa pot poden
pugui puguin fa fan fer s' t' m' n' mai encara doncs""".split()
_ES_STOP = """el la los las un una unos unas de del al y o ni pero porque que como cuando donde él ella ellos ellas yo tú
nosotros vosotros usted ustedes me te se nos os le les lo en no su sus mi mis tu tus con sin por para sobre entre hasta
desde es son era eran fue ser estar está están ha han he has hemos haber muy más menos también todo toda todos todas
ya sí solo sólo otro otra otros otras mismo misma puede pueden hay esto eso este esta estos estas ese esa esos esas
aquel aquella nunca aún pues""".split()
STOPWORDS = frozenset(w.lower() for w in _CA_STOP + _ES_STOP)

# Keep letters, digits, and the Catalan middle dot / apostrophes inside tokens (l·l, l'home handled below).
_TOKEN_RE = re.compile(r"[^\W_]+(?:[·'’][^\W_]+)*", re.UNICODE)


def _char_ngrams(text: str, n: int) -> Counter:
    s = "".join(text.split())
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF score in 0-100 (sacrebleu-style: whitespace removed, P/R averaged over orders 1..n)."""
    hyp = unicodedata.normalize("NFC", hyp)
    ref = unicodedata.normalize("NFC", ref)
    if not hyp.strip() and not ref.strip():
        return 100.0
    if not hyp.strip() or not ref.strip():
        return 0.0
    precs, recs = [], []
    for k in range(1, n + 1):
        h, r = _char_ngrams(hyp, k), _char_ngrams(ref, k)
        nh, nr = sum(h.values()), sum(r.values())
        if nh == 0 or nr == 0:
            continue  # order longer than a string: skipped (sacrebleu's "effective order")
        match = sum((h & r).values())
        precs.append(match / nh)
        recs.append(match / nr)
    if not precs:
        return 0.0
    p, r = float(np.mean(precs)), float(np.mean(recs))
    if p + r == 0:
        return 0.0
    b2 = beta ** 2
    return 100.0 * (1 + b2) * p * r / (b2 * p + r)


def chrf_distance(a: str, b: str) -> float:
    """Symmetric chrF distance in [0, 1]: 1 - (chrF(a,b) + chrF(b,a)) / 200."""
    return float(1.0 - (chrf(a, b) + chrf(b, a)) / 200.0)


def content_words(text: str) -> set[str]:
    t = unicodedata.normalize("NFC", text)
    for ph in PLACEHOLDERS:
        t = t.replace(ph, " ")
    toks = (m.group(0).lower() for m in _TOKEN_RE.finditer(t))
    return {w for w in toks if w not in STOPWORDS}


def jaccard_distance(a: str, b: str) -> float:
    """1 - Jaccard similarity of content-word sets (0 if both sets are empty)."""
    sa, sb = content_words(a), content_words(b)
    if not sa and not sb:
        return 0.0
    return float(1.0 - len(sa & sb) / len(sa | sb))


LEXICAL_METHODS = {"chrf": chrf_distance, "jaccard": jaccard_distance}


def pair_distances(method: str, texts_a, texts_b) -> np.ndarray:
    """Row-wise distances between two equally long lists of texts for a lexical method."""
    if method not in LEXICAL_METHODS:
        raise KeyError(f"unknown lexical method {method!r}; choose from {sorted(LEXICAL_METHODS)}")
    if len(texts_a) != len(texts_b):
        raise ValueError("texts_a and texts_b must have the same length")
    fn = LEXICAL_METHODS[method]
    return np.array([fn(a, b) for a, b in zip(texts_a, texts_b)], dtype=float)
