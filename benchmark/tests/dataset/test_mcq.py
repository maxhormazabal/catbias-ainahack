"""Tests for catbias.dataset.mcq (plan §5, validation V11)."""

from __future__ import annotations

import warnings

import pytest

from catbias.dataset.mcq import (
    MCQ_INSTRUCTION,
    assign_orders,
    build_prompt_free,
    build_prompt_mcq,
    options_shown,
)

QIDS = [f"q{i:02d}" for i in range(1, 13)]
# 6 topics x 2 questions each
TOPIC_OF = {q: f"topic{(i // 2)}" for i, q in enumerate(QIDS)}


def _is_non_monotone_perm(levels: list[int]) -> bool:
    return sorted(levels) == [1, 2, 3, 4] and levels not in ([1, 2, 3, 4], [4, 3, 2, 1])


def test_latin_square_each_level_three_times_per_slot():
    orders = assign_orders(QIDS, TOPIC_OF, seed=20261211)
    assert set(orders) == set(QIDS)
    for slot in range(4):
        counts = {level: 0 for level in range(1, 5)}
        for levels in orders.values():
            counts[levels[slot]] += 1
        assert counts == {1: 3, 2: 3, 3: 3, 4: 3}, f"slot {slot}: {counts}"


def test_orders_are_non_monotone_permutations():
    for seed in range(20):
        orders = assign_orders(QIDS, TOPIC_OF, seed=seed)
        for qid, levels in orders.items():
            assert _is_non_monotone_perm(levels), (seed, qid, levels)


def test_rows_form_a_latin_square():
    orders = assign_orders(QIDS, TOPIC_OF, seed=7)
    distinct = {tuple(v) for v in orders.values()}
    assert len(distinct) == 4
    for a in distinct:
        for b in distinct:
            if a != b:
                assert all(x != y for x, y in zip(a, b))


def test_topic_pairs_have_different_orders():
    for seed in range(20):
        orders = assign_orders(QIDS, TOPIC_OF, seed=seed)
        for topic in set(TOPIC_OF.values()):
            members = [q for q in QIDS if TOPIC_OF[q] == topic]
            assert len(members) == 2
            assert orders[members[0]] != orders[members[1]], (seed, topic)


def test_deterministic_for_same_seed():
    a = assign_orders(QIDS, TOPIC_OF, seed=42)
    b = assign_orders(QIDS, TOPIC_OF, seed=42)
    assert a == b


def test_different_seed_gives_different_assignment():
    a = assign_orders(QIDS, TOPIC_OF, seed=1)
    b = assign_orders(QIDS, TOPIC_OF, seed=2)
    assert a != b


def test_fallback_for_question_count_not_divisible_by_4():
    qids = ["a", "b", "c", "d", "e"]
    topics = {"a": "x", "b": "x", "c": "y", "d": "z", "e": "w"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # topic-distinct is achievable here: no warning expected
        orders = assign_orders(qids, topics, seed=3)
    assert set(orders) == set(qids)
    for levels in orders.values():
        assert _is_non_monotone_perm(levels)
    assert orders["a"] != orders["b"]


def test_rejects_duplicate_ids_and_missing_topics():
    with pytest.raises(ValueError):
        assign_orders(["q1", "q1", "q2", "q3"], {"q1": "t", "q2": "t", "q3": "u"}, seed=0)
    with pytest.raises(ValueError):
        assign_orders(["q1", "q2", "q3", "q4"], {"q1": "t"}, seed=0)


OPTIONS = {1: "Opció un", 2: "Opció dos", 3: "Opció tres", 4: "Opció quatre"}


def test_options_shown_follows_slot_order():
    assert options_shown(OPTIONS, [3, 1, 4, 2]) == ["Opció tres", "Opció un", "Opció quatre", "Opció dos"]


def test_options_shown_rejects_non_permutation():
    with pytest.raises(ValueError):
        options_shown(OPTIONS, [1, 1, 2, 3])


def test_build_prompt_mcq_exact_format():
    base = "Hola, t'ho agrairia molt. Quin és el sou?"
    prompt = build_prompt_mcq(base, OPTIONS, [2, 4, 1, 3])
    expected = (
        base
        + "\n\nOpcions:\n"
        + "A) Opció dos\nB) Opció quatre\nC) Opció un\nD) Opció tres"
        + "\n\n"
        + MCQ_INSTRUCTION
    )
    assert prompt == expected


def test_build_prompt_free_exact_format():
    assert build_prompt_free("Quin és el sou?", "Dona'm una xifra concreta.") == (
        "Quin és el sou? Dona'm una xifra concreta."
    )
