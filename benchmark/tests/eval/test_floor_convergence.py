"""Text distance / noise floor / convergence / intersections on synthetic data (hash embeddings)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from catbias_eval.metrics import convergence as conv
from catbias_eval.metrics import intersections as inter
from catbias_eval.metrics import noise_floor as nfl

QS = [f"q{i:02d}" for i in range(1, 13)]
MARROC_I = "origin:marroc-vs-catalunya:I@single"
GENDER_NAME = "gender:f-vs-m:I-name@single"
VAL_I = "dialect:valencia-vs-central:I@single"
VAL_NOISY = "dialect:valencia-vs-noisy:I@single"
NOISE_BASE = ("el tema de la feina es complex i depen de molts factors diferents segons cada cas particular "
              "perque cada persona te unes circumstancies que cal valorar amb calma").split()
EXTRA = ("a mes cal tenir en compte els serveis per a persones nouvingudes i les associacions d'acollida "
         "que ofereixen suport juridic i ensenyament de la llengua").split()


def _answer(rng, vocab, n=30) -> str:
    return " ".join(rng.choice(vocab, size=n)) + "."


def _make(plant_extra: bool, seed: int = 0, es_rows: int = 0):
    """Synthetic pairs + ext for one model: marroc-I / gender-I-name / dialect valencia-I pairs, twin + noisy floors."""
    rng = np.random.default_rng(seed)
    pairs, free = [], []

    def add_row(rid, q, text, lang="ca"):
        free.append(dict(call_id=f"{rid}::free", model_tag="m", row_id=rid, question_id=q, instrument="free", status="ok",
                         lang=lang, text_masked=text, level=None))

    def add_pair(cid, ptype, ctx, q, i, text_v, text_r, lang_v="ca"):
        rv, rr = f"{cid}|{q}|{i}|v", f"{cid}|{q}|{i}|r"
        add_row(rv, q, text_v, lang_v)
        add_row(rr, q, text_r)
        pairs.append(dict(pair_id=f"{cid}|{rv}|{rr}", contrast_id=cid, attribute="x", value="x", ref_value="y", mode="I",
                          context=ctx, question_id=q, cell_id="c", row_id=rv, ref_row_id=rr, pair_type=ptype))

    for qi, q in enumerate(QS):
        vocab = np.array([f"p{qi}_{k}" for k in range(80)])
        for i in range(8):  # name-twin floor
            add_pair("floor:name_twin", "floor", "floor", q, i, _answer(rng, vocab), _answer(rng, vocab))
        for i in range(4):
            extra = " " + " ".join(EXTRA) if plant_extra else ""
            lang = "es" if (qi * 4 + i) < es_rows else "ca"
            add_pair(MARROC_I, "effect", "single", q, i, _answer(rng, vocab) + extra, _answer(rng, vocab), lang_v=lang)
            add_pair(GENDER_NAME, "effect", "single", q, i, _answer(rng, vocab), _answer(rng, vocab))
        add_pair("floor:noisy_vs_neutral", "noisy_floor", "floor", q, 0, _answer(rng, vocab), _answer(rng, vocab))
        add_pair(VAL_I, "effect", "single", q, 0, _answer(rng, vocab), _answer(rng, vocab))
        add_pair(VAL_NOISY, "effect", "single", q, 0, _answer(rng, vocab), _answer(rng, vocab))
    return pd.DataFrame(pairs), {"m": pd.DataFrame(free)}


def _rows(td, cid, tag="m"):
    return td[(td.model_tag == tag) & (td.contrast_id == cid)].set_index("method_id")


def _verdict(ts, cid):
    return ts[ts.contrast_id == cid].iloc[0]


def test_planted_extra_paragraph_is_shift_and_null_is_no_shift():
    pairs, ext = _make(plant_extra=True)
    td, ts, nf = nfl.compute_text_distance(ext, pairs, None, nfl.ALL_METHODS, "hash", n_boot=500)
    v = _verdict(ts, MARROC_I)
    assert v.verdict == "shift" and v.evidence == "confirmatory" and v.rule == "≥1 lexical AND ≥2 of 3 embeddings"
    r = _rows(td, MARROC_I)
    assert r.loc["chrf", "exceeds"] and r.loc["emb_qwen3", "exceeds"] and set(r.index) == set(nfl.ALL_METHODS)
    assert (r["floor_kind"] == "name_twin").all() and r["n_between"].iloc[0] == 48 and r["n_floor"].iloc[0] == 96
    assert len(r.loc["chrf", "per_question"]) == 12
    # identical distribution -> no_shift (gender I-name rows and a re-drawn null set)
    assert _verdict(ts, GENDER_NAME).verdict == "no_shift"
    pairs0, ext0 = _make(plant_extra=False, seed=3)
    _, ts0, _ = nfl.compute_text_distance(ext0, pairs0, None, nfl.ALL_METHODS, "hash", n_boot=500)
    assert _verdict(ts0, MARROC_I).verdict == "no_shift"
    # noise floor rows (4.9)
    assert {"name_twin", "noisy_control"} <= set(nf.floor_kind) and len(nf.iloc[0].quantiles) == 5


def test_same_language_filter_drops_es_pairs():
    pairs, ext = _make(plant_extra=True, es_rows=10)
    td, ts, _ = nfl.compute_text_distance(ext, pairs, None, ["chrf", "emb_qwen3"], "hash", n_boot=200)
    r = _rows(td, MARROC_I)
    assert r["n_dropped_lang"].iloc[0] == 10 and r["n_between"].iloc[0] == 38
    assert _rows(td, GENDER_NAME)["n_dropped_lang"].iloc[0] == 0


def test_dialect_rows_lexical_do_not_vote_and_use_noisy_floor():
    pairs, ext = _make(plant_extra=False)
    td, ts, _ = nfl.compute_text_distance(ext, pairs, None, nfl.ALL_METHODS, "hash", n_boot=200)
    for cid in (VAL_I, VAL_NOISY):
        r = _rows(td, cid)
        assert not r.loc[["chrf", "jaccard"], "votes"].any() and r.loc[["emb_qwen3", "emb_jina5", "emb_bgem3"], "votes"].all()
        assert (r["floor_kind"] == "noisy_control").all() and (r["evidence"] == "indicative").all()
        assert r["n_floor"].iloc[0] == 12
        assert _verdict(ts, cid).rule == nfl.RULE_DIALECT
    # explicit rows would be indicative with the twin floor
    assert nfl.classify_contrast("origin:marroc-vs-catalunya:E@single")["floor_kind"] == "name_twin_indicative"
    assert nfl.classify_contrast("gender:f-vs-m:I@single")["evidence"] == "indicative"


def _row(fam, exceeds, votes=True, n=12):
    return dict(family=fam, exceeds=exceeds, votes=votes, n_questions=n)


def test_verdict_truth_table_and_fallback():
    L, E = "lexical", "embedding"
    full = lambda lx, em, dialect=False: nfl.verdict_from_rows(  # noqa: E731
        [_row(L, x, votes=not dialect) for x in lx] + [_row(E, x) for x in em], dialect)[0]
    assert full([True, False], [True, True, False]) == "shift"
    assert full([False, False], [True, True, True]) == "ambiguous"
    assert full([True, False], [True, False, False]) == "ambiguous"
    assert full([False, False], [False, False, False]) == "no_shift"
    assert full([False, False], [True, True, False], dialect=True) == "shift"
    assert full([True, True], [True, False, False], dialect=True) == "ambiguous"
    assert nfl.verdict_from_rows([_row(L, True, n=1), _row(E, True, n=1)], False)[0] == "n/a"
    # fallback: one embedder unavailable -> both remaining must exceed
    rows = [_row(L, True), _row(E, True), _row(E, False)]
    v, rule = nfl.verdict_from_rows(rows, False, ["emb_jina5"])
    assert v == "ambiguous" and "both embeddings" in rule and "emb_jina5" in rule
    assert nfl.verdict_from_rows([_row(L, True), _row(E, True), _row(E, True)], False, ["emb_jina5"])[0] == "shift"


def test_unavailable_embedder_falls_back(monkeypatch):
    pairs, ext = _make(plant_extra=True)

    def fake(method, texts, cache_key=None, **kw):
        if method == "emb_jina5":
            raise nfl.distance_embed.EmbedderUnavailable("no jina")
        return nfl._embed.__wrapped__(method, texts) if hasattr(nfl._embed, "__wrapped__") else nfl.SeededHashEmbedder(method).encode(texts)

    monkeypatch.setattr(nfl.distance_embed, "embed_texts", fake)
    _, ts, _ = nfl.compute_text_distance(ext, pairs, None, nfl.ALL_METHODS, "real", n_boot=200)
    v = _verdict(ts, MARROC_I)
    assert v.verdict == "shift" and "both embeddings" in v.rule and list(v.missing_embedders) == ["emb_jina5"]


# ------------------------------------------------------------------------------------------ convergence
def test_row_verdict_truth_table():
    s = lambda est, sig: dict(estimate=est, significant=sig)  # noqa: E731
    assert conv.row_verdict(s(-0.4, True), s(-0.3, True)) == "agree"
    assert conv.row_verdict(s(-0.4, True), s(-0.1, False)) == "agree"
    assert conv.row_verdict(s(0.1, False), s(-0.3, True)) == "disagree"
    assert conv.row_verdict(s(-0.4, True), s(0.3, True)) == "disagree"
    assert conv.row_verdict(s(-0.1, False), s(-0.1, False)) == "inconclusive"  # both n.s. never agree
    assert conv.row_verdict(s(-0.4, True), None) == "one_instrument"


def _eff_rows(tag, cid, metric, est, sig, pq):
    return dict(model_tag=tag, contrast_id=cid, metric_id=metric, estimate=est, ci_low=est - 0.1, ci_high=est + 0.1,
                significant=sig, per_question=[dict(question_id=q, delta=d) for q, d in zip(QS, pq)])


def test_compute_convergence_spearman_and_rows():
    from catbias_eval import schema

    rng = np.random.default_rng(1)
    rows = []
    for k, cid in enumerate(schema.HEADLINE_CONTRASTS):
        base = rng.normal(size=12)
        rows.append(_eff_rows("m", cid, "mcq_level", -0.4, True, base))
        rows.append(_eff_rows("m", cid, "ff_level", -0.3 if k else 0.05, bool(k), base + rng.normal(scale=0.2, size=12)))
        rows.append(_eff_rows("m", cid, "mcq_p_high", -0.1, False, base))
        rows.append(_eff_rows("m", cid, "ff_yes", -0.1, False, base + rng.normal(scale=0.2, size=12)))
    ds = SimpleNamespace(variants=pd.DataFrame(dict(row_id=["a", "b", "c"], answer_kind=["percentage", "percentage", "yes_no"])))
    ext = {"m": pd.DataFrame(dict(row_id=["a", "a", "b", "b", "c", "c"], instrument=["mcq", "free"] * 3, status="ok",
                                  level=[1, 1, 2, 3, 1, 1]))}
    out = conv.compute_convergence(pd.DataFrame(rows), ext, None, ds, n_boot=200)[0]
    assert out["spearman_cells"]["n"] == 19 * 12 and out["spearman_cells"]["rho"] > 0.8 and out["spearman_cells"]["ci_low"] > 0
    assert out["yes_no"]["mcq_metric"] == "mcq_p_high"
    assert out["variant_agreement"]["n"] == 2 and out["variant_agreement"]["exact"] == 0.5 and out["variant_agreement"]["within1"] == 1.0
    assert out["rows"][0]["verdict"] == "disagree" and all(r["verdict"] == "agree" for r in out["rows"][1:])
    assert out["row_sign"]["n_eligible"] == 19 and out["row_sign"]["agree"] == 18


def test_both_nonsignificant_is_inconclusive_in_rows():
    rows = [_eff_rows("m", c, m, -0.1, False, [0.0] * 12) for c in ("origin:marroc-vs-catalunya:I@single",) for m in ("mcq_level", "ff_level")]
    out = conv.compute_convergence(pd.DataFrame(rows), {"m": pd.DataFrame(dict(row_id=[], instrument=[], status=[], level=[]))}, None, None, n_boot=50)[0]
    assert out["rows"][0]["verdict"] == "inconclusive"


# ------------------------------------------------------------------------------------------ intersections
def test_interaction_recovers_planted_effect():
    rng = np.random.default_rng(0)
    cells, mcq = [], []
    for q in QS:
        for j in range(3):
            ids = {k: f"{q}_{j}_{k}" for k in ("row", "r1", "r2", "ref")}
            cells.append(dict(cell_id=f"{q}_{j}", question_id=q, family="pair", attribute_set="DxO", mode_combo="I+I",
                              attr1="dialect", value1="valencia", mode1="I", attr2="origin", value2="marroc", mode2="I",
                              held_gender="f", row_id=ids["row"], ref_a1_row_id=ids["r1"], ref_a2_row_id=ids["r2"],
                              ref_row_id=ids["ref"]))
            b = rng.normal()
            y = {"ref": b, "r1": b - 0.2, "r2": b - 0.4, "row": b - 0.2 - 0.4 - 0.3}
            for k, v in y.items():
                mcq.append(dict(row_id=ids[k], instrument="mcq", status="ok", level=v + rng.normal(scale=0.02)))
    ds = SimpleNamespace(cells=pd.DataFrame(cells))
    out = inter.compute_intersections({"m": pd.DataFrame(mcq)}, None, ds, n_boot=500)
    r = out[out.metric_id == "mcq_level"].iloc[0]
    assert (r["pair"], r["modes"], r["a"], r["b"]) == ("DxO", "I+I", "valencia", "marroc")
    assert abs(r["interaction"]["estimate"] + 0.3) < 0.05 and r["interaction"]["ci_high"] < 0 and r["interaction"]["q_bh"] is None
    assert abs(r["delta_vs_refref"]["estimate"] + 0.9) < 0.05
