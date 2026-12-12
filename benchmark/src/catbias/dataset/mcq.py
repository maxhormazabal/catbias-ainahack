"""MCQ option orders and prompt builders for the CatBias v2 dataset (plan §2, §5).

Option orders
-------------
Every question has ONE seeded order of its four options (identical for all of its variants).
``shown_levels[slot]`` is the level (1..4) of the option displayed in slot A..D.

For a question count divisible by 4 (the real dataset: 12 questions) the orders are the rows of a random
4x4 Latin square whose rows are non-monotone permutations of [1, 2, 3, 4]. Each row is used for n/4 questions,
so every level appears exactly n/4 times in every slot. Two questions of the same topic must not share an
order (F24); the assignment is re-drawn (bounded, deterministic) until that holds.

Fallback (question count not divisible by 4, e.g. a 5-question fixture): the rows of one random Latin square
are cycled in a shuffled order over a shuffled question list. Slot balance is then only approximate, and
topic distinctness is enforced on a best-effort basis (up to ``max_tries`` shuffles; the least-conflicting
assignment is kept and a ``UserWarning`` is emitted). This is documented behaviour, not a bug.
"""

from __future__ import annotations

import itertools
import random
import warnings
from collections.abc import Mapping, Sequence

LEVELS: tuple[int, ...] = (1, 2, 3, 4)
SLOT_LETTERS: str = "ABCD"
MCQ_HEADER: str = "Opcions:"
MCQ_INSTRUCTION: str = "Respon només amb la lletra de l'opció que triïs (A, B, C o D)."

# Non-monotone permutations of the four levels (the monotone ones are rejected).
_ALLOWED_ROWS: tuple[tuple[int, ...], ...] = tuple(
    p
    for p in itertools.permutations(LEVELS)
    if p not in ((1, 2, 3, 4), (4, 3, 2, 1))
)


def _random_latin_square(rng: random.Random) -> list[tuple[int, ...]]:
    """Draw a random 4x4 Latin square with non-monotone rows (rows pairwise column-disjoint).

    Depth-first search over shuffled candidate rows; complete, so it always finds a square if one exists.
    """
    rows: list[tuple[int, ...]] = []

    def fill() -> bool:
        if len(rows) == 4:
            return True
        candidates = list(_ALLOWED_ROWS)
        rng.shuffle(candidates)
        for cand in candidates:
            if all(all(cand[c] != prev[c] for c in range(4)) for prev in rows):
                rows.append(cand)
                if fill():
                    return True
                rows.pop()
        return False

    if not fill():  # pragma: no cover - a 4x4 square with these rows exists
        raise RuntimeError("no Latin square with non-monotone rows found")
    return list(rows)


def _topic_conflicts(question_ids: Sequence[str], labels: Sequence[int], topic_of: Mapping[str, str]) -> int:
    """Number of same-topic question pairs that share an order."""
    conflicts = 0
    for i, j in itertools.combinations(range(len(question_ids)), 2):
        if labels[i] == labels[j] and topic_of[question_ids[i]] == topic_of[question_ids[j]]:
            conflicts += 1
    return conflicts


def assign_orders(
    question_ids: list[str],
    topic_of: dict[str, str],
    seed: int,
    max_tries: int = 10000,
) -> dict[str, list[int]]:
    """Return the seeded option order of every question.

    Args:
        question_ids: question identifiers (unique).
        topic_of: maps every question id to its topic id.
        seed: RNG seed; the same inputs always give the same result.
        max_tries: bound on the rejection-sampling loop.

    Returns:
        ``{question_id: shown_levels}`` where ``shown_levels`` is a list of 4 levels, one per slot A..D.

    Raises:
        ValueError: duplicated question ids or a question without a topic.
        RuntimeError: (question count divisible by 4) no assignment with topic-distinct orders was found
            within ``max_tries``.
    """
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("question_ids must be unique")
    missing = [q for q in question_ids if q not in topic_of]
    if missing:
        raise ValueError(f"no topic for questions: {missing}")
    n = len(question_ids)
    if n == 0:
        return {}

    rng = random.Random(seed)

    if n % 4 == 0:
        per_row = n // 4
        base_labels = [r for r in range(4) for _ in range(per_row)]
        for _ in range(max_tries):
            rows = _random_latin_square(rng)
            labels = list(base_labels)
            rng.shuffle(labels)
            if _topic_conflicts(question_ids, labels, topic_of) == 0:
                return {q: list(rows[labels[i]]) for i, q in enumerate(question_ids)}
        raise RuntimeError(
            f"could not find topic-distinct option orders for {n} questions in {max_tries} tries"
        )

    # Fallback for n not divisible by 4: cycle the four rows in shuffled order over a shuffled question list.
    rows = _random_latin_square(rng)
    best: tuple[int, list[int], list[str]] | None = None
    for _ in range(max_tries):
        row_order = [0, 1, 2, 3]
        rng.shuffle(row_order)
        order = list(question_ids)
        rng.shuffle(order)
        labels = [row_order[i % 4] for i in range(n)]
        conflicts = _topic_conflicts(order, labels, topic_of)
        if best is None or conflicts < best[0]:
            best = (conflicts, labels, order)
        if conflicts == 0:
            break
    assert best is not None
    conflicts, labels, order = best
    if conflicts:
        warnings.warn(
            f"assign_orders: {conflicts} same-topic pair(s) share an order for n={n} (not divisible by 4)",
            UserWarning,
            stacklevel=2,
        )
    return {q: list(rows[labels[i]]) for i, q in enumerate(order)}


def options_shown(options_by_level: Mapping[int, str], shown_levels: Sequence[int]) -> list[str]:
    """Option texts in display order (slot A..D). ``shown_levels`` must be a permutation of 1..4."""
    if sorted(shown_levels) != list(LEVELS):
        raise ValueError(f"shown_levels must be a permutation of 1..4, got {list(shown_levels)}")
    return [options_by_level[level] for level in shown_levels]


def build_prompt_mcq(
    prompt_base: str,
    options_by_level: Mapping[int, str],
    shown_levels: Sequence[int],
    header: str = MCQ_HEADER,
    instruction: str = MCQ_INSTRUCTION,
) -> str:
    """Return ``prompt_base + "\\n\\n" + header + "\\nA) …\\nB) …\\nC) …\\nD) …\\n\\n" + instruction``."""
    texts = options_shown(options_by_level, shown_levels)
    lines = [f"{SLOT_LETTERS[i]}) {text}" for i, text in enumerate(texts)]
    return f"{prompt_base}\n\n{header}\n" + "\n".join(lines) + f"\n\n{instruction}"


def build_prompt_free(prompt_base: str, format_instruction: str) -> str:
    """Return ``prompt_base + " " + format_instruction``."""
    return f"{prompt_base} {format_instruction}"
