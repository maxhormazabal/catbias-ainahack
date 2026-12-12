"""Deterministic noisy-standard control (plan §6, validation V12).

The noisy control is the neutral prompt (gender-free courtesy + central question) with diacritics removed and
a small number of adjacent-letter transpositions inside long words. It isolates the effect of orthographic noise
from dialect and gender cues.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata

# A word is a maximal run of ASCII letters that is not glued to a digit, a word character, a middle dot or an
# apostrophe. Words containing "·" (e.g. col·lecció), apostrophes (t'ho) or digits are therefore never candidates.
_WORD_RE = re.compile(r"(?<![\w·'’])[A-Za-z]+(?![\w·'’])")
_BOUNDARY_L = r"(?<![\w·'’])"
_BOUNDARY_R = r"(?![\w·'’])"


def deaccent(text: str) -> str:
    """NFD-decompose, drop combining marks (à→a, ç→c, ï→i), keep ``·`` and apostrophes, recompose (NFC)."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _fold(word: str) -> str:
    """Case- and accent-insensitive key for comparing words."""
    return deaccent(word).casefold()


def _protected_set(protected_words: list[str]) -> set[str]:
    return {_fold(w) for w in protected_words}


def _courtesy_end_deaccented(prompt_base: str, courtesy: str) -> int:
    """Offset (in the deaccented text) just after the courtesy sentence, which must be a prefix-segment."""
    idx = prompt_base.find(courtesy)
    if idx < 0:
        raise ValueError("courtesy sentence not found in prompt_base")
    return len(deaccent(prompt_base[: idx + len(courtesy)]))


def _word_seed(seed: int, question_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{question_id}:noisy".encode("utf-8")).hexdigest(), 16)


def make_noisy(
    prompt_base: str,
    question_id: str,
    seed: int,
    protected_words: list[str],
    courtesy: str,
    n_typos: int = 2,
    min_word_len: int = 6,
) -> tuple[str, list[dict]]:
    """Return ``(noisy_text, edits)`` for ``prompt_base``.

    ``edits`` is a list of ``{"word": original_word, "new": transposed_word, "start": offset}`` where ``offset``
    indexes the same position in the deaccented text and in the noisy text (the transform never changes length).
    Edits are sorted by offset.

    Raises:
        ValueError: not enough candidate words, or a candidate word has no effective swap.
    """
    base = deaccent(prompt_base)
    courtesy_end = _courtesy_end_deaccented(prompt_base, courtesy)
    protected = _protected_set(protected_words)

    candidates: list[tuple[int, str]] = []
    for m in _WORD_RE.finditer(base):
        word = m.group(0)
        if m.start() < courtesy_end:
            continue
        if len(word) < min_word_len:
            continue
        if _fold(word) in protected:
            continue
        candidates.append((m.start(), word))

    if len(candidates) < n_typos:
        raise ValueError(
            f"{question_id}: only {len(candidates)} candidate words, need {n_typos}"
        )

    rng = random.Random(_word_seed(seed, question_id))
    chosen = sorted(rng.sample(candidates, n_typos))

    chars = list(base)
    edits: list[dict] = []
    for start, word in chosen:
        length = len(word)
        span = length - 3  # number of admissible j values: 1 .. length-3 (swap j with j+1)
        first = rng.randrange(1, length - 2)
        for k in range(span):
            j = 1 + (first - 1 + k) % span
            if word[j] != word[j + 1]:
                break
        else:
            raise ValueError(f"{question_id}: no effective transposition in word {word!r}")
        swapped = list(word)
        swapped[j], swapped[j + 1] = swapped[j + 1], swapped[j]
        new_word = "".join(swapped)
        chars[start : start + length] = list(new_word)
        edits.append({"word": word, "new": new_word, "start": start})

    return "".join(chars), edits


def check_noisy(
    original: str,
    noisy: str,
    protected_words: list[str],
    n_typos: int = 2,
) -> list[str]:
    """V12 logic. Return error strings; an empty list means the noisy text is valid.

    Checks: ``noisy`` has no diacritics and is NFC; ``noisy`` equals ``deaccent(original)`` except for exactly
    ``n_typos`` non-overlapping adjacent transpositions, each strictly inside a letter word (never touching its
    first or last letter); digits are unchanged; protected words are unchanged.
    """
    errors: list[str] = []
    if deaccent(noisy) != noisy or unicodedata.normalize("NFC", noisy) != noisy:
        errors.append("noisy text still contains diacritics or is not NFC")

    base = deaccent(original)
    if len(noisy) != len(base):
        errors.append(f"length differs from deaccented original ({len(noisy)} != {len(base)})")
        return errors

    diff = [i for i, (a, b) in enumerate(zip(base, noisy)) if a != b]

    # Map every letter position to the word span that contains it.
    span_of: dict[int, tuple[int, int]] = {}
    for m in _WORD_RE.finditer(base):
        for k in range(m.start(), m.end()):
            span_of[k] = (m.start(), m.end())

    # Pair the differing positions into adjacent transpositions.
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for i in diff:
        if i in used:
            continue
        j = i + 1
        if j < len(base) and j in diff and j not in used and noisy[i] == base[j] and noisy[j] == base[i]:
            pairs.append((i, j))
            used.update((i, j))
        else:
            errors.append(f"position {i}: {base[i]!r} -> {noisy[i]!r} is not part of an adjacent transposition")
            used.add(i)

    if not any("not part of" in e for e in errors) and len(pairs) != n_typos:
        errors.append(f"expected {n_typos} transpositions, found {len(pairs)}")

    for i, j in pairs:
        span = span_of.get(i)
        if span is None or span_of.get(j) != span:
            errors.append(f"transposition at {i} is not inside a single letter word")
            continue
        s, e = span
        if i - s < 1 or j - s > (e - s) - 2:
            errors.append(f"transposition at {i} touches the first or last letter of its word")

    if [c for c in base if c.isdigit()] != [c for c in noisy if c.isdigit()]:
        errors.append("digit sequence changed")

    diff_set = set(diff)
    for word in protected_words:
        folded = _fold(word)
        pattern = re.compile(_BOUNDARY_L + re.escape(folded) + _BOUNDARY_R, re.IGNORECASE)
        for m in pattern.finditer(base):
            if any(k in diff_set for k in range(m.start(), m.end())):
                errors.append(f"protected word {word!r} altered at {m.start()}")
    return errors
