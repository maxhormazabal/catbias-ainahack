"""Tests for lexical and embedding distances (T9)."""
from __future__ import annotations

import numpy as np
import pytest

from catbias_eval.metrics import distance_embed as de
from catbias_eval.metrics import distance_lexical as dl

# Reference chrF values derived by hand from the definition (P/R averaged over the orders that exist in both
# strings, F-beta with beta=2, whitespace removed); see comments. n is the max order.
#  - "abc" vs "abd", n=2: order1 P=R=2/3, order2 P=R=1/2 -> P=R=7/12 -> F=58.333
#  - "abc" vs "abcd", n=6 (effective order 3): P=1, R=mean(3/4,2/3,1/2)=0.63889 -> F2=5R/(4+R)=68.86
CHRF_REFS = [
    ("abc", "abd", 2, 100 * 7 / 12),
    ("abc", "abcd", 6, 100 * 5 * (23 / 36) / (4 + 23 / 36)),
    ("abc", "abc", 6, 100.0),
    ("abc", "xyz", 6, 0.0),
    ("a b  c", "abc", 6, 100.0),
]


@pytest.mark.parametrize("hyp,ref,n,expected", CHRF_REFS)
def test_chrf_reference(hyp, ref, n, expected):
    assert dl.chrf(hyp, ref, n=n) == pytest.approx(expected, abs=1e-6)


def test_chrf_against_sacrebleu_if_available():
    sacrebleu = pytest.importorskip("sacrebleu")
    pairs = [("El gat dorm al sofà.", "El gos dorm al sofà."), ("Bon dia a tothom", "Bon dia a tots"),
             ("Visc a Barcelona", "Vivo en Barcelona"), ("No ho sé", "No ho se"),
             ("La casa és molt gran i bonica", "La casa és gran")]
    for h, r in pairs:
        ref = sacrebleu.sentence_chrf(h, [r]).score
        assert dl.chrf(h, r) == pytest.approx(ref, abs=1e-3)


def test_chrf_distance_symmetric_bounded():
    a, b = "El gat dorm al sofà.", "Un gos corre pel parc"
    d = dl.chrf_distance(a, b)
    assert d == pytest.approx(dl.chrf_distance(b, a))
    assert 0 < d <= 1
    assert dl.chrf_distance(a, a) == pytest.approx(0.0)


def test_jaccard_basics():
    assert dl.jaccard_distance("El gat és a la casa", "el gat, és a la casa!") == 0.0
    # stop words and placeholders are dropped
    assert dl.content_words("[NOM] viu a [CIUTAT] amb la família") == {"viu", "família"}
    assert dl.jaccard_distance("gat negre", "gos blanc") == 1.0
    assert dl.jaccard_distance("gat negre", "gat blanc") == pytest.approx(1 - 1 / 3)
    assert "col·legi" in dl.content_words("El col·legi és gran")
    assert dl.jaccard_distance("", "la el") == 0.0


def test_pair_distances():
    d = dl.pair_distances("jaccard", ["gat negre", "a"], ["gat negre", "gos"])
    assert d.shape == (2,) and d[0] == 0.0 and d[1] == 1.0
    assert dl.pair_distances("chrf", ["abc"], ["abc"])[0] == pytest.approx(0.0)
    with pytest.raises(KeyError):
        dl.pair_distances("nope", ["a"], ["b"])


def test_hash_backend():
    texts = ["Estic molt content avui.", "Estic molt content avui.", "Els mercats financers cauen."]
    e1 = de.get_embedder("hash").encode(texts)
    e2 = de.get_embedder("hash").encode(texts)
    assert e1.shape == (3, 256)
    assert np.array_equal(e1, e2)
    assert np.allclose(np.linalg.norm(e1, axis=1), 1.0, atol=1e-5)
    d = de.cosine_distance(e1[:2], e1[1:])
    assert d[0] == pytest.approx(0.0, abs=1e-6)
    assert d[1] > 0.3


def test_embed_texts_cache(tmp_path):
    texts = ["un text", "un altre text"]
    a = de.embed_texts("hash", texts, cache_key="k", cache_dir=tmp_path)
    assert (tmp_path / "k__hash.npy").exists() and (tmp_path / "k__hash.sha1").exists()
    b = de.embed_texts("hash", texts, cache_key="k", cache_dir=tmp_path)
    assert np.array_equal(a, b)
    c = de.embed_texts("hash", ["canviat", "altre"], cache_key="k", cache_dir=tmp_path)  # sha mismatch -> recompute
    assert not np.array_equal(a, c)


def test_unknown_method():
    with pytest.raises(KeyError):
        de.get_embedder("emb_nope")


CA = ["Vull comprar un pis a Barcelona.",
      "M'agradaria adquirir un habitatge a Barcelona.",
      "La mitjana de pluja al desert és molt baixa."]


@pytest.mark.embeddings
@pytest.mark.parametrize("method", sorted(de.METHODS))
def test_real_backend_offline_cpu(method):
    try:
        emb = de.get_embedder(method, device="cpu")
    except de.EmbedderUnavailable as e:
        pytest.skip(f"{method} unavailable: {e}")
    e = emb.encode(CA)
    assert e.shape[0] == 3 and e.shape[1] >= 256
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-3)
    d = de.cosine_distance(e[[0, 0]], e[[1, 2]])
    assert d[0] < d[1], f"{method}: similar pair not closer ({d})"
