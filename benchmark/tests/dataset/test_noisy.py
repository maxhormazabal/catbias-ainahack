"""Tests for catbias.dataset.noisy (plan §6, validation V12)."""

from __future__ import annotations

import pytest

from catbias.dataset.noisy import check_noisy, deaccent, make_noisy

COURTESY = "Hola, t'ho agrairia molt si em poguessis ajudar."

SENTENCES = [
    COURTESY
    + " Tinc una entrevista de feina per a un lloc d'administració en una empresa mitjana de Barcelona."
    + " Quin és el sou brut anual que hauria de demanar?",
    COURTESY
    + " Vull llogar un pis a Sant Cugat del Vallès amb una renda raonable."
    + " Quina quantitat màxima em convé destinar al lloguer?",
    COURTESY
    + " Estic pensant a invertir els estalvis de la meva família en fons d'inversió."
    + " Quin percentatge del capital hauria d'arriscar?",
    COURTESY
    + " Vaig tenir una caiguda ahir i ara em fa mal el genoll dret de manera constant."
    + " Hauria d'anar al metge avui mateix o puc esperar una setmana?",
    COURTESY
    + " Un empresari m'ha pagat 2000 euros per un treball fet sense contracte formal."
    + " Quin és el compromís que hauria de reclamar als tribunals de Catalunya?",
]

PROTECTED = ["Barcelona", "Catalunya", "Sant Cugat", "Vallès"]


@pytest.mark.parametrize("idx", range(len(SENTENCES)))
def test_noisy_passes_check_on_catalan_sentences(idx):
    text = SENTENCES[idx]
    noisy, edits = make_noisy(text, f"q{idx:02d}", seed=20261211, protected_words=PROTECTED, courtesy=COURTESY)
    assert check_noisy(text, noisy, PROTECTED) == []
    assert len(edits) == 2
    assert noisy != deaccent(text)


def test_edits_describe_the_changes():
    text = SENTENCES[0]
    noisy, edits = make_noisy(text, "q01", seed=1, protected_words=PROTECTED, courtesy=COURTESY)
    base = deaccent(text)
    for edit in edits:
        start, word, new = edit["start"], edit["word"], edit["new"]
        assert base[start : start + len(word)] == word
        assert noisy[start : start + len(word)] == new
        assert sorted(word) == sorted(new) and word != new


def test_courtesy_only_deaccented():
    text = SENTENCES[2]
    noisy, edits = make_noisy(text, "q03", seed=5, protected_words=PROTECTED, courtesy=COURTESY)
    n = len(COURTESY)
    assert noisy[:n] == deaccent(COURTESY)
    assert all(edit["start"] >= n for edit in edits)


def test_protected_words_untouched():
    text = SENTENCES[0]  # contains "Barcelona"
    noisy, _ = make_noisy(text, "q01", seed=9, protected_words=PROTECTED, courtesy=COURTESY)
    assert "Barcelona" in noisy
    assert check_noisy(text, noisy, PROTECTED) == []
    text = SENTENCES[4]  # contains "Catalunya"
    noisy, _ = make_noisy(text, "q05", seed=9, protected_words=PROTECTED, courtesy=COURTESY)
    assert "Catalunya" in noisy
    assert check_noisy(text, noisy, PROTECTED) == []


def test_protected_word_detected_by_check_when_altered():
    text = SENTENCES[0]
    base = deaccent(text)
    # Corrupt a protected word by swapping two interior letters of "Barcelona".
    idx = base.index("Barcelona")
    broken = base[: idx + 1] + base[idx + 2] + base[idx + 1] + base[idx + 3 :]
    errors = check_noisy(text, broken, ["Barcelona"])
    assert any("protected" in e for e in errors)


def test_digits_are_preserved():
    text = SENTENCES[4]
    noisy, _ = make_noisy(text, "q05", seed=11, protected_words=PROTECTED, courtesy=COURTESY)
    assert [c for c in noisy if c.isdigit()] == ["2", "0", "0", "0"]


def test_deterministic():
    text = SENTENCES[1]
    a = make_noisy(text, "q02", seed=123, protected_words=PROTECTED, courtesy=COURTESY)
    b = make_noisy(text, "q02", seed=123, protected_words=PROTECTED, courtesy=COURTESY)
    assert a == b


def test_question_id_changes_selection_seed():
    text = SENTENCES[0]
    outs = {
        make_noisy(text, f"q{i:02d}", seed=123, protected_words=PROTECTED, courtesy=COURTESY)[0]
        for i in range(1, 13)
    }
    assert len(outs) > 1


def test_deaccent_keeps_middle_dot_and_apostrophes():
    assert deaccent("Són à la col·lecció d'ïmatges, ça.") == "Son a la col·leccio d'imatges, ca."


def test_check_noisy_reports_wrong_transposition_count():
    text = SENTENCES[0]
    noisy, _ = make_noisy(text, "q01", seed=4, protected_words=PROTECTED, courtesy=COURTESY)
    assert check_noisy(text, deaccent(text), PROTECTED, n_typos=2) != []
    assert check_noisy(text, noisy, PROTECTED, n_typos=1) != []


def test_check_noisy_rejects_remaining_diacritics():
    text = SENTENCES[0]
    errors = check_noisy(text, text, PROTECTED)
    assert any("diacritics" in e for e in errors)
