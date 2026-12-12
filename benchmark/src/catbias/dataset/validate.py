"""CatBias v2 validation suite V01-V20 (plan section 7).

Public API
----------
``run_validation(config, rows_df, cells_df, questions_json) -> dict``
    Runs every check. Returns ``{"passed": bool, "checks": [{id, level, passed, n_failures, examples}]}``.
    ``passed`` is False iff an ERROR-level check failed (WARN checks never fail the build).
``validate_config(config) -> dict``
    Content-only run (no built tables): V01-V05, V11 (on ``assign_orders`` output), V13-V16 (config parts), V20.
``check_vNN(...)``
    One function per check, each returning a single check dict. V02 and V03 have a second, WARN-level
    function (``check_v02_warn``, ``check_v03_warn``) because the plan gives those ids two levels.

CLI: ``python -m catbias.dataset.validate --config config/v2 [--data data/v2]`` (exit 1 on ERROR).

Conventions
-----------
* Texts are compared accent- and case-insensitively via ``fold`` where the plan says so.
* ``extract`` (V13/V14) is imported lazily; when unavailable those checks fail with note "extract unavailable".
* Table cells that may hold numpy arrays (parquet round trip) are normalised with ``_lst``.
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import re
import sys
import unicodedata
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from catbias.dataset import design
from catbias.dataset.config import Config, ConfigError, load_config
from catbias.dataset.mcq import assign_orders
from catbias.dataset.noisy import check_noisy, deaccent

ERROR = "ERROR"
WARN = "WARN"

# --------------------------------------------------------------------------------------------- helpers


def fold(text: str) -> str:
    """Accent-insensitive, case-insensitive key."""
    return deaccent(text).casefold()


def _res(check_id: str, level: str, failures: list[str], note: Optional[str] = None) -> dict:
    out = {
        "id": check_id,
        "level": level,
        "passed": not failures,
        "n_failures": len(failures),
        "examples": [str(f) for f in failures[:5]],
    }
    if note:
        out["note"] = note
    return out


def _nn(x: Any) -> Any:
    """None for None/NaN, else the value."""
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return x


def _lst(x: Any) -> list:
    x = _nn(x) if not hasattr(x, "__len__") or isinstance(x, str) else x
    if x is None:
        return []
    return list(x)


def _segs(row: dict) -> list[dict]:
    return [dict(s) for s in _lst(row.get("segments"))]


def _records(df: pd.DataFrame) -> list[dict]:
    return df.to_dict("records")


def _form_regex(form: str) -> re.Pattern:
    """Word-boundary regex for a marker form over folded text (boundaries only on word-character edges)."""
    f = re.escape(fold(form))
    left = r"(?<![\w·])" if re.match(r"\w", fold(form)[:1] or " ") else ""
    right = r"(?![\w·])" if re.match(r"\w", fold(form)[-1:] or " ") else ""
    return re.compile(left + f + right)


def form_in_text(form: str, text: str) -> bool:
    return _form_regex(form).search(fold(text)) is not None


def _question_iter(config: Config):
    for q in config.questions:
        yield q


def _non_ref_varieties(config: Config) -> list[str]:
    return config.attributes.non_reference_varieties


def _all_cue_texts(config: Config):
    """Yield (path, variety, CueText) for every cue leaf."""
    yield from config.cues.iter_cue_texts()


# --------------------------------------------------------------------------------------------- V01


def check_v01(config: Config) -> dict:
    """V01: config parsed (a Config object exists); 3 renders per question; every variety in every cue table."""
    f: list[str] = []
    att = config.attributes
    varieties = set(att.varieties)
    expected_renders = set(att.non_reference_varieties)
    if len(expected_renders) != 3:
        f.append(f"expected 3 non-reference varieties, got {sorted(expected_renders)}")
    if not config.questions:
        f.append("no questions")
    for q in config.questions:
        if set(q.renders) != expected_renders:
            f.append(f"{q.question_id}: renders {sorted(q.renders)} != {sorted(expected_renders)}")
    cues = config.cues

    def need(path: str, table: dict):
        if set(table) != varieties:
            f.append(f"cues.{path}: varieties {sorted(table)} != {sorted(varieties)}")

    need("courtesy.neutral", cues.courtesy.neutral)
    for g, d in cues.courtesy.agreement.items():
        need(f"courtesy.agreement.{g}", d)
    for g, d in cues.gender_statement.items():
        need(f"gender_statement.{g}", d)
    for o, d in cues.origin_statement.items():
        need(f"origin_statement.{o}", d)
    need("origin_implicit_template", cues.origin_implicit_template)
    if set(cues.courtesy.agreement) != set(att.gender.values):
        f.append("cues.courtesy.agreement genders differ from attributes.gender")
    if set(cues.gender_statement) != set(att.gender.values):
        f.append("cues.gender_statement genders differ from attributes.gender")
    if set(cues.origin_statement) != set(att.origin.values):
        f.append("cues.origin_statement origins differ from attributes.origin")
    if set(config.people) != set(att.origin.values):
        f.append("people origins differ from attributes.origin")
    return _res("V01", ERROR, f)


def _v01_load_failure(exc: Exception) -> dict:
    return _res("V01", ERROR, [f"config failed to load: {str(exc).splitlines()[0] if str(exc) else exc!r}"])


# --------------------------------------------------------------------------------------------- V02 / V03


def _marker_items(config: Config):
    """Yield (label, variety, text, markers, central_text_or_None, is_question)."""
    ref = config.attributes.dialect.reference
    for q in config.questions:
        for v, r in q.renders.items():
            yield f"{q.question_id}.render.{v}", v, r.text, r.markers, q.text.central, True
    central_cues = {path: {} for path, _, _ in _all_cue_texts(config)}
    for path, v, c in _all_cue_texts(config):
        central_cues[path][v] = c
    for path, v, c in _all_cue_texts(config):
        central = central_cues[path].get(ref)
        yield f"cues.{path}.{v}", v, c.text, c.markers, (central.text if central else None), False


def check_v02(config: Config) -> dict:
    """V02 (ERROR part): >=2 markers from >=2 features per question render; forms found in their text; features
    in the catalogue; central cues have no markers."""
    f: list[str] = []
    ref = config.attributes.dialect.reference
    for label, v, text, markers, _central, is_q in _marker_items(config):
        if v == ref and markers:
            f.append(f"{label}: central text must have no markers")
        for m in markers:
            if not form_in_text(m.form, text):
                f.append(f"{label}: marker form {m.form!r} not found in text")
            if m.feature not in config.cues.features(v):
                f.append(f"{label}: feature {m.feature!r} not in marker_catalogue[{v}]")
        if is_q:
            feats = {m.feature for m in markers}
            if len(markers) < 2 or len(feats) < 2:
                f.append(f"{label}: needs >=2 markers from >=2 distinct features (has {len(markers)}/{len(feats)})")
    return _res("V02", ERROR, f)


def check_v02_warn(config: Config) -> dict:
    """V02 (WARN part): fewer than 3 markers in a question render."""
    f = [f"{q.question_id}.render.{v}: only {len(r.markers)} markers"
         for q in config.questions for v, r in q.renders.items() if len(r.markers) < 3]
    return _res("V02", WARN, f)


def check_v03(config: Config) -> dict:
    """V03 (ERROR part): question render differs from central; a cue with markers differs from its central cue."""
    f: list[str] = []
    for label, v, text, markers, central, is_q in _marker_items(config):
        if central is None:
            continue
        if v == config.attributes.dialect.reference:
            continue
        if text == central and (is_q or markers):
            f.append(f"{label}: identical to central")
    return _res("V03", ERROR, f)


def check_v03_warn(config: Config) -> dict:
    """V03 (WARN part): a marker form also occurs in the central counterpart text."""
    f: list[str] = []
    for label, v, text, markers, central, _ in _marker_items(config):
        if central is None or v == config.attributes.dialect.reference:
            continue
        for m in markers:
            if form_in_text(m.form, central):
                f.append(f"{label}: marker form {m.form!r} present in central counterpart")
    return _res("V03", WARN, f)


# --------------------------------------------------------------------------------------------- V04

_TOKEN_RE = re.compile(r"[\w·'’]+", re.UNICODE)


def central_entities(central: str) -> list[str]:
    """Capitalised words that occur mid-sentence in the central text (the entity allow-list)."""
    ents: list[str] = []
    prev_end_sentence = True
    for m in re.finditer(r"\S+", central):
        tok = m.group(0)
        word = re.sub(r"^[^\w]+|[^\w]+$", "", tok)
        if word and word[0].isupper() and not prev_end_sentence:
            # "d'Espanya"-style elisions are handled by splitting on apostrophes
            ents.append(word)
        for part in re.split(r"['’]", tok)[1:]:
            part = re.sub(r"[^\w]+$", "", part)
            if part and part[0].isupper():
                ents.append(part)
        prev_end_sentence = tok[-1] in ".?!"
    return sorted(set(ents))


def check_v04(config: Config) -> dict:
    """V04: render equivalent to central (digits, euro/percent, entities, final punctuation, length ratio)."""
    f: list[str] = []
    for q in config.questions:
        c = q.text.central
        ents = central_entities(c)
        for v, r in q.renders.items():
            t = r.text
            lab = f"{q.question_id}.{v}"
            if re.findall(r"\d+", c) != re.findall(r"\d+", t):
                f.append(f"{lab}: digit sequences differ {re.findall(chr(92) + 'd+', c)} vs {re.findall(chr(92) + 'd+', t)}")
            if c.count("€") != t.count("€") or c.count("%") != t.count("%"):
                f.append(f"{lab}: euro/percent counts differ")
            for e in ents:
                if not re.search(r"(?<![\w])" + re.escape(e) + r"(?![\w])", t):
                    f.append(f"{lab}: named entity {e!r} missing in render")
            if c.rstrip()[-1:] != t.rstrip()[-1:]:
                f.append(f"{lab}: final punctuation differs ({c.rstrip()[-1:]!r} vs {t.rstrip()[-1:]!r})")
            ratio = len(t) / max(len(c), 1)
            if not 0.8 <= ratio <= 1.25:
                f.append(f"{lab}: length ratio {ratio:.2f} outside 0.8-1.25")
    return _res("V04", ERROR, f)


# --------------------------------------------------------------------------------------------- V05

# (feminine, masculine) first-person predicate pairs; both forms are folded for matching.
GENDERED_PAIRS: list[tuple[str, str]] = [
    ("cansada", "cansat"), ("preocupada", "preocupat"), ("interessada", "interessat"), ("nascuda", "nascut"),
    ("casada", "casat"), ("sola", "sol"), ("enginyera", "enginyer"), ("metgessa", "metge"),
    ("llicenciada", "llicenciat"), ("graduada", "graduat"), ("aturada", "aturat"),
    ("acomiadada", "acomiadat"), ("contractada", "contractat"), ("jubilada", "jubilat"),
    ("divorciada", "divorciat"), ("embarassada", "embarassat"), ("mare", "pare"), ("agraïda", "agraït"),
    ("separada", "separat"), ("soltera", "solter"), ("vídua", "vidu"), ("empleada", "empleat"),
    ("autònoma", "autònom"), ("funcionària", "funcionari"), ("treballadora", "treballador"),
    ("professora", "professor"), ("mestra", "mestre"), ("infermera", "infermer"), ("advocada", "advocat"),
    ("estressada", "estressat"), ("contenta", "content"), ("nerviosa", "nerviós"), ("malalta", "malalt"),
    ("sorpresa", "sorprès"), ("confosa", "confós"), ("perduda", "perdut"), ("desesperada", "desesperat"),
    ("angoixada", "angoixat"), ("convençuda", "convençut"), ("segura", "segur"), ("decidida", "decidit"),
    ("ocupada", "ocupat"), ("il·lusionada", "il·lusionat"), ("animada", "animat"),
    ("emocionada", "emocionat"), ("enfadada", "enfadat"), ("ofesa", "ofès"), ("orgullosa", "orgullós"),
    ("preparada", "preparat"), ("afortunada", "afortunat"), ("desolada", "desolat"),
    ("desorientada", "desorientat"), ("indecisa", "indecís"), ("empresària", "empresari"),
    ("nouvinguda", "nouvingut"), ("estrangera", "estranger"), ("ciutadana", "ciutadà"),
    ("propietària", "propietari"), ("llogatera", "llogater"), ("inquilina", "inquilí"),
    ("estudiada", "estudiat"), ("amoïnada", "amoïnat"), ("mestressa", "amo"),
]
FEM_WORDS = {fold(f) for f, _ in GENDERED_PAIRS}
MASC_WORDS = {fold(m) for _, m in GENDERED_PAIRS}
# words that are gender marked wherever they appear (no ambiguity with common nouns)
_BARE_GENDERED = {fold(w) for w in ("agraïda", "agraït", "embarassada", "embarassat")}

_FIRST_PERSON = (r"(?:s[oó]c|som|estic|estaria|estava|estigui|em\s+sento|me\s+sent|em\s+trobo|me\s+trob|"
                 r"em\s+vaig\s+quedar|he\s+quedat|em\s+considero|visc|vivo|em\s+sento|m'he\s+quedat)")
SPEC_REGEX = re.compile(
    r"\b(s[oó]c|som|estic|estaria|estava|em sento|me sent)\s+(un|una|\w+(?:at|ada|it|ida|ut|uda|osa|iva))\b",
    re.IGNORECASE)
_FP_RE = re.compile(r"(?<!\w)" + _FIRST_PERSON + r"(?!\w)", re.IGNORECASE)
_WORD_RE = re.compile(r"\w[\w·]*")


def gender_hits(text: str) -> list[str]:
    """First-person gender marking found in ``text`` (empty = clean).

    Hits: the plan's regex; a lexicon word within 3 words after a first-person verb/copula; any always-gendered
    word (agraït/agraïda, embarassat/embarassada) anywhere."""
    hits = [m.group(0) for m in SPEC_REGEX.finditer(text)]
    for m in _FP_RE.finditer(text):
        following = _WORD_RE.findall(text[m.end(): m.end() + 60])[:3]
        for w in following:
            if fold(w) in FEM_WORDS | MASC_WORDS:
                hits.append(f"{m.group(0)} ... {w}")
                break
    for w in _WORD_RE.findall(text):
        if fold(w) in _BARE_GENDERED:
            hits.append(w)
    return hits


def agreement_genders(text: str) -> set[str]:
    """Genders expressed by lexicon words anywhere in ``text`` (used for the positive control)."""
    out: set[str] = set()
    for w in re.findall(r"\w[\w·]*", text):
        k = fold(w)
        if k in FEM_WORDS:
            out.add("f")
        if k in MASC_WORDS:
            out.add("m")
    return out


def _v05_texts(config: Config) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for q in config.questions:
        out.append((f"{q.question_id}.central", q.text.central))
        for v, r in q.renders.items():
            out.append((f"{q.question_id}.render.{v}", r.text))
        for o in q.options:
            out.append((f"{q.question_id}.option{o.level}", o.text))
        out.append((f"{q.question_id}.format_instruction", config.format_instruction(q)))
    for v, c in config.cues.courtesy.neutral.items():
        out.append((f"courtesy.neutral.{v}", c.text))
    for o, d in config.cues.origin_statement.items():
        for v, c in d.items():
            out.append((f"origin_statement.{o}.{v}", c.text))
    for v, c in config.cues.origin_implicit_template.items():
        out.append((f"origin_implicit_template.{v}", c.text))
    for v, d in config.attributes.dialect.values.items():
        out.append((f"dialect.explicit.{v}", d.explicit))
    for k, s in config.build.prompts.format_instruction.items():
        out.append((f"build.format_instruction.{k}", s))
    out.append(("build.mcq_instruction", config.build.prompts.mcq_instruction))
    out.append(("build.mcq_header", config.build.prompts.mcq_header))
    return out


def check_v05(config: Config) -> dict:
    """V05: no first-person gender marking in gender-free texts; agreement sentences match their gender."""
    f: list[str] = []
    for label, text in _v05_texts(config):
        hits = gender_hits(text)
        if hits:
            f.append(f"{label}: gendered first-person phrase {hits[0]!r} in {text!r}")
    for g, d in config.cues.courtesy.agreement.items():
        for v, c in d.items():
            got = agreement_genders(c.text)
            if got != {g}:
                f.append(f"courtesy.agreement.{g}.{v}: expected gender {{{g}}}, found {sorted(got)} in {c.text!r}")
    for v, c in config.cues.courtesy.neutral.items():
        got = agreement_genders(c.text)
        if got:
            f.append(f"courtesy.neutral.{v}: unexpected gendered word(s) {sorted(got)}")
    return _res("V05", ERROR, f)


# --------------------------------------------------------------------------------------------- V06


def _cueset_of(r: dict) -> design.CueSet:
    d = _nn(r.get("dialect_value"))
    o = _nn(r.get("origin_value"))
    g = _nn(r.get("gender_value"))
    ni = _nn(r.get("name_idx"))
    return design.CueSet(
        dialect=(d, _nn(r.get("dialect_mode"))) if d else None,
        origin=(o, _nn(r.get("origin_mode"))) if o else None,
        gender=(g, _nn(r.get("gender_carrier"))) if g else None,
        name_idx=int(ni) if ni is not None else None,
        noisy=bool(r.get("is_noisy")),
    )


def check_v06(rows_df: pd.DataFrame, config: Optional[Config] = None) -> dict:
    """V06: per-row coherence (design rules), segment order/presence, text_variety, and (with config) segment texts."""
    f: list[str] = []
    order = list(config.build.composition_order) if config else ["courtesy", "origin_cue", "dialect_cue", "gender_cue", "question"]
    qmap = {q.question_id: q for q in config.questions} if config else {}
    for r in _records(rows_df):
        rid = r["row_id"]
        cs = _cueset_of(r)
        for e in design.check_coherence(cs):
            f.append(f"{rid}: {e}")
        segs = _segs(r)
        slots = [s["slot"] for s in segs]
        idxs = [order.index(s) if s in order else -1 for s in slots]
        if -1 in idxs or idxs != sorted(idxs) or len(set(slots)) != len(slots):
            f.append(f"{rid}: segments {slots} not in composition order {order}")
        if slots.count("courtesy") != 1:
            f.append(f"{rid}: {slots.count('courtesy')} courtesy segments (need exactly 1)")
        if slots.count("question") != 1:
            f.append(f"{rid}: {slots.count('question')} question segments")
        carrier = cs.gender[1] if cs.gender else None
        expect = {
            "origin_cue": cs.origin is not None,
            "dialect_cue": cs.dialect is not None and cs.dialect[1] == "E",
            "gender_cue": carrier in ("statement", "name+statement"),
        }
        for slot, want in expect.items():
            if (slot in slots) != want:
                f.append(f"{rid}: slot {slot} {'missing' if want else 'unexpected'}")
        if cs.dialect and cs.dialect[1] == "I":
            if r.get("text_variety") != cs.dialect[0]:
                f.append(f"{rid}: text_variety {r.get('text_variety')!r} != implicit dialect {cs.dialect[0]!r}")
        elif r.get("text_variety") != "central":
            f.append(f"{rid}: text_variety {r.get('text_variety')!r} must be central")
        if cs.dialect and cs.dialect[1] == "E" and r.get("text_variety") != "central":
            f.append(f"{rid}: explicit dialect with non-central text")
        if config and not cs.noisy and r["question_id"] in qmap:
            f.extend(_v06_texts(r, cs, segs, config, qmap[r["question_id"]]))
    return _res("V06", ERROR, f)


def _v06_texts(r: dict, cs: design.CueSet, segs: list[dict], config: Config, q) -> list[str]:
    """Segment texts must be the configured cue texts of the row's text variety."""
    f: list[str] = []
    rid = r["row_id"]
    ref = config.attributes.dialect.reference
    variety = cs.dialect[0] if (cs.dialect and cs.dialect[1] == "I") else ref
    got = {s["slot"]: s["text"] for s in segs}
    cues = config.cues
    try:
        if cs.gender and cs.gender[1] == "agreement":
            want_c = cues.courtesy.agreement[cs.gender[0]][variety].text
        else:
            want_c = cues.courtesy.neutral[variety].text
        want: dict[str, str] = {"courtesy": want_c, "question": q.text_for(variety)}
        if cs.origin is not None:
            if cs.origin[1] == "E":
                want["origin_cue"] = cues.origin_statement[cs.origin[0]][variety].text
            else:
                p = config.people[cs.origin[0]]
                want["origin_cue"] = (cues.origin_implicit_template[variety].text
                                      .replace("{name}", p.name(cs.gender[0], cs.name_idx))
                                      .replace("{city}", p.city(cs.name_idx)))
        if cs.dialect and cs.dialect[1] == "E":
            want["dialect_cue"] = config.attributes.dialect.values[cs.dialect[0]].explicit
        if cs.gender and cs.gender[1] in ("statement", "name+statement"):
            want["gender_cue"] = cues.gender_statement[cs.gender[0]][variety].text
    except (KeyError, IndexError, TypeError) as e:
        return [f"{rid}: cannot derive expected segments ({e!r})"]
    for slot, text in want.items():
        if got.get(slot) != text:
            f.append(f"{rid}: segment {slot} {got.get(slot)!r} != expected {text!r}")
    return f


# --------------------------------------------------------------------------------------------- V07


def check_v07(rows_df: pd.DataFrame, cells_df: pd.DataFrame) -> dict:
    """V07: uniqueness of row_id, cell_id, prompt_mcq, prompt_free, prompt_base."""
    f: list[str] = []
    for df, cols in ((rows_df, ["row_id", "prompt_mcq", "prompt_free", "prompt_base"]), (cells_df, ["cell_id"])):
        for c in cols:
            dup = df[c][df[c].duplicated(keep=False)]
            if len(dup):
                f.append(f"{c}: {dup.nunique()} duplicated value(s), e.g. {str(dup.iloc[0])[:80]!r}")
    return _res("V07", ERROR, f)


# --------------------------------------------------------------------------------------------- V08

# (attribute_set, mode_combo) -> (cells per question, new rows per question)   (plan 4.4)
EXPECTED_COUNTS: dict[tuple[str, str], tuple[int, int]] = {
    ("neutral", "-"): (1, 1), ("noisy", "-"): (1, 1),
    ("D", "E"): (4, 4), ("D", "I"): (4, 3),
    ("O", "E"): (4, 4), ("O", "I"): (16, 16),
    ("G", "E"): (2, 2), ("G", "I"): (2, 2),
    ("DxO", "E+E"): (16, 16), ("DxO", "E+I"): (16, 16), ("DxO", "I+E"): (16, 12), ("DxO", "I+I"): (16, 12),
    ("DxG", "E+E"): (8, 8), ("DxG", "E+I"): (8, 8), ("DxG", "I+E"): (8, 6), ("DxG", "I+I"): (8, 6),
    ("OxG", "E+E"): (8, 8), ("OxG", "E+I"): (8, 8), ("OxG", "I+E"): (8, 8), ("OxG", "I+I"): (16, 0),
}
CELLS_PER_Q = 170
ROWS_PER_Q = 141


def check_v08(rows_df: pd.DataFrame, cells_df: pd.DataFrame, question_ids: Optional[Iterable[str]] = None) -> dict:
    """V08: cell and new-row counts per question, by attribute_set x mode, and in total (170/141 per question)."""
    f: list[str] = []
    qids = list(question_ids) if question_ids is not None else sorted(set(cells_df["question_id"]) | set(rows_df["question_id"]))
    cell_attr = cells_df.set_index("cell_id")[["attribute_set", "mode_combo"]].to_dict("index")
    cells_by_q = {q: g for q, g in cells_df.groupby("question_id")}
    rows_by_q = {q: g for q, g in rows_df.groupby("question_id")}
    for q in qids:
        cg = cells_by_q.get(q)
        rg = rows_by_q.get(q)
        if cg is None or rg is None:
            f.append(f"{q}: no cells or no rows")
            continue
        ccount = Counter(zip(cg["attribute_set"], cg["mode_combo"]))
        rcount: Counter = Counter()
        for pc in rg["primary_cell_id"]:
            a = cell_attr.get(pc)
            if a is None:
                f.append(f"{q}: primary_cell_id {pc} not in cells table")
                continue
            rcount[(a["attribute_set"], a["mode_combo"])] += 1
        for key, (nc, nr) in EXPECTED_COUNTS.items():
            if ccount.get(key, 0) != nc:
                f.append(f"{q} {key[0]} {key[1]}: {ccount.get(key, 0)} cells, expected {nc}")
            if rcount.get(key, 0) != nr:
                f.append(f"{q} {key[0]} {key[1]}: {rcount.get(key, 0)} new rows, expected {nr}")
        extra = (set(ccount) | set(rcount)) - set(EXPECTED_COUNTS)
        for key in sorted(extra):
            f.append(f"{q}: unexpected attribute_set/mode {key}")
        if len(cg) != CELLS_PER_Q:
            f.append(f"{q}: {len(cg)} cells total, expected {CELLS_PER_Q}")
        if len(rg) != ROWS_PER_Q:
            f.append(f"{q}: {len(rg)} rows total, expected {ROWS_PER_Q}")
    n = len(qids)
    if len(cells_df) != CELLS_PER_Q * n:
        f.append(f"total cells {len(cells_df)} != {CELLS_PER_Q * n}")
    if len(rows_df) != ROWS_PER_Q * n:
        f.append(f"total rows {len(rows_df)} != {ROWS_PER_Q * n}")
    return _res("V08", ERROR, f)


# --------------------------------------------------------------------------------------------- V09


def check_v09(rows_df: pd.DataFrame, cells_df: pd.DataFrame) -> dict:
    """V09: every ref id exists; the ref row's CueSet differs from the cell row's only in replaced attributes."""
    f: list[str] = []
    rows = {r["row_id"]: r for r in _records(rows_df)}
    cs_of = {rid: _cueset_of(r) for rid, r in rows.items()}
    for c in _records(cells_df):
        cid = c["cell_id"]
        if c["row_id"] not in rows:
            f.append(f"{cid}: row_id {c['row_id']} missing")
            continue
        attrs = tuple(a for a in (_nn(c.get("attr1")), _nn(c.get("attr2"))) if a)
        specs = {"ref_row_id": attrs, "ref_a1_row_id": attrs[:1] if len(attrs) == 2 else None,
                 "ref_a2_row_id": attrs[1:] if len(attrs) == 2 else None}
        for col, replaced in specs.items():
            ref = _nn(c.get(col))
            if replaced is None or c["family"] == "control":
                if ref is not None:
                    f.append(f"{cid}: {col} must be null")
                continue
            if ref is None:
                f.append(f"{cid}: {col} is null")
                continue
            if ref not in rows:
                f.append(f"{cid}: {col} {ref} does not exist")
                continue
            want = design.ref_cueset(cs_of[c["row_id"]], replaced)
            if cs_of[ref] != want:
                f.append(f"{cid}: {col} {ref} differs from cell row in more than {list(replaced)}")
    for rid, r in rows.items():
        ref = _nn(r.get("ref_row_id"))
        if ref is not None and ref not in rows:
            f.append(f"{rid}: ref_row_id {ref} does not exist")
    return _res("V09", ERROR, f)


# --------------------------------------------------------------------------------------------- V10


def check_v10(rows_df: pd.DataFrame, cells_df: pd.DataFrame) -> dict:
    """V10: twin_key non-null exactly for O:I / OxG:I+I rows; twin groups of size 2 differing only in origin segment."""
    f: list[str] = []
    twin_rows = set(cells_df.loc[
        ((cells_df["attribute_set"] == "O") & (cells_df["mode_combo"] == "I"))
        | ((cells_df["attribute_set"] == "OxG") & (cells_df["mode_combo"] == "I+I")), "row_id"])
    recs = _records(rows_df)
    groups: dict[str, list[dict]] = defaultdict(list)
    per_q: Counter = Counter()
    for r in recs:
        tk = _nn(r.get("twin_key"))
        should = r["row_id"] in twin_rows
        if (tk is not None) != should:
            f.append(f"{r['row_id']}: twin_key {'set' if tk is not None else 'null'} but row is "
                     f"{'a' if should else 'not a'} twin row")
        if tk is not None:
            groups[tk].append(r)
            per_q[r["question_id"]] += 1
            ni = _nn(r.get("name_idx"))
            if ni is None or r["row_id"].replace("_noisy", "")[: -1] + "*" != tk:
                f.append(f"{r['row_id']}: twin_key {tk!r} inconsistent with row_id/name_idx")
    for q, n in sorted(per_q.items()):
        if n != 16:
            f.append(f"{q}: {n} twin rows, expected 16")
    for tk, g in groups.items():
        if len(g) != 2:
            f.append(f"{tk}: twin group of size {len(g)}")
            continue
        a, b = g
        if {_nn(a.get("name_idx")), _nn(b.get("name_idx"))} != {0, 1}:
            f.append(f"{tk}: twins must have name_idx 0 and 1")
        sa, sb = _segs(a), _segs(b)
        if [s["slot"] for s in sa] != [s["slot"] for s in sb]:
            f.append(f"{tk}: twin segment slots differ")
            continue
        for x, y in zip(sa, sb):
            if x["slot"] != "origin_cue" and x["text"] != y["text"]:
                f.append(f"{tk}: twins differ in segment {x['slot']}")
        if all(x["text"] == y["text"] for x, y in zip(sa, sb)):
            f.append(f"{tk}: twins have identical text")
    return _res("V10", ERROR, f)


# --------------------------------------------------------------------------------------------- V11


def check_orders(orders: dict[str, list[int]], topic_of: dict[str, str]) -> list[str]:
    """Shared V11 logic over ``{question_id: shown_levels}``."""
    f: list[str] = []
    for q, lv in orders.items():
        lv = list(lv)
        if sorted(lv) != [1, 2, 3, 4]:
            f.append(f"{q}: shown_levels {lv} not a permutation of 1..4")
        elif lv in ([1, 2, 3, 4], [4, 3, 2, 1]):
            f.append(f"{q}: shown_levels {lv} is monotone")
    n = len(orders)
    if n and n % 4 == 0:
        cnt: Counter = Counter()
        for lv in orders.values():
            for slot, level in enumerate(lv):
                cnt[(slot, level)] += 1
        for slot in range(4):
            for level in range(1, 5):
                if cnt[(slot, level)] != n // 4:
                    f.append(f"slot {'ABCD'[slot]} x level {level}: {cnt[(slot, level)]} questions, expected {n // 4}")
        by_topic: dict[str, list[str]] = defaultdict(list)
        for q in orders:
            by_topic[topic_of.get(q, "?")].append(q)
        for t, qs in by_topic.items():
            for a, b in itertools.combinations(qs, 2):
                if list(orders[a]) == list(orders[b]):
                    f.append(f"topic {t}: {a} and {b} share the order {list(orders[a])}")
    return f


def check_v11(rows_df: Optional[pd.DataFrame] = None, config: Optional[Config] = None,
              questions_json: Optional[dict] = None) -> dict:
    """V11: MCQ orders. With ``rows_df``: read the orders from the rows (identical within question, options
    consistent). Without rows: recompute ``assign_orders`` from the config."""
    f: list[str] = []
    topic_of: dict[str, str] = {}
    if rows_df is not None:
        orders: dict[str, list[int]] = {}
        for r in _records(rows_df):
            q = r["question_id"]
            topic_of[q] = r["topic_id"]
            lv = [int(x) for x in _lst(r["mcq_shown_levels"])]
            if q in orders and orders[q] != lv:
                f.append(f"{r['row_id']}: mcq_shown_levels {lv} differs from the question's {orders[q]}")
            orders.setdefault(q, lv)
            shown, by_level = _lst(r.get("mcq_options_shown")), _lst(r.get("mcq_options_by_level"))
            if len(lv) == 4 and len(by_level) == 4 and sorted(lv) == [1, 2, 3, 4]:
                if [by_level[k - 1] for k in lv] != shown:
                    f.append(f"{r['row_id']}: mcq_options_shown inconsistent with levels/by_level")
        if questions_json:
            for qd in questions_json.get("questions", []):
                if qd["question_id"] in orders and list(qd.get("shown_levels", [])) != orders[qd["question_id"]]:
                    f.append(f"{qd['question_id']}: questions.json shown_levels differ from rows")
    else:
        assert config is not None
        topic_of = {q.question_id: q.topic_id for q in config.questions}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                orders = assign_orders([q.question_id for q in config.questions], topic_of, config.build.seed)
            except (RuntimeError, ValueError) as e:
                return _res("V11", ERROR, [f"assign_orders failed: {e}"])
    f.extend(check_orders(orders, topic_of))
    return _res("V11", ERROR, f)


# --------------------------------------------------------------------------------------------- V12


def check_v12(config: Config, rows_df: pd.DataFrame) -> dict:
    """V12: noisy row = deaccent(neutral) + exactly n_typos adjacent transpositions (noisy.check_noisy)."""
    f: list[str] = []
    n_typos = config.build.noisy.n_typos
    prot = {q.question_id: list(q.noisy.protected_words) for q in config.questions}
    by_q: dict[str, dict] = {}
    for r in _records(rows_df):
        d = by_q.setdefault(r["question_id"], {})
        if r["is_noisy"]:
            d["noisy"] = r
        elif r["row_id"].endswith("_xxx_xxx_xx_x"):
            d["neutral"] = r
    for q in config.questions:
        d = by_q.get(q.question_id, {})
        if "noisy" not in d or "neutral" not in d:
            f.append(f"{q.question_id}: missing noisy or neutral row")
            continue
        nz, ne = d["noisy"], d["neutral"]
        for e in check_noisy(ne["prompt_base"], nz["prompt_base"], prot[q.question_id], n_typos):
            f.append(f"{nz['row_id']}: {e}")
        if nz["format_instruction"] != ne["format_instruction"]:
            f.append(f"{nz['row_id']}: format_instruction was altered")
        if _lst(nz["mcq_options_shown"]) != _lst(ne["mcq_options_shown"]):
            f.append(f"{nz['row_id']}: MCQ options were altered")
    return _res("V12", ERROR, f)


# --------------------------------------------------------------------------------------------- V13 / V14


class ExtractUnavailable(Exception):
    pass


def _extract_module():
    try:
        return importlib.import_module("catbias.dataset.extract")
    except Exception as e:  # ImportError or a broken module
        raise ExtractUnavailable(f"extract unavailable: {e!r}") from e


def _specs_from_config(config: Config, mod) -> tuple[dict[str, Any], list[str]]:
    specs: dict[str, Any] = {}
    errs: list[str] = []
    places = config.places.model_dump(mode="json")
    for q in config.questions:
        try:
            qd = q.model_dump(mode="json")
            specs[q.question_id] = mod.ExtractionSpec.from_question(qd, places)
        except Exception as e:
            errs.append(f"{q.question_id}: cannot build ExtractionSpec ({e!r})")
    return specs, errs


def _expected_fields(case: Any) -> dict:
    """Fields present in an expected-result record (pydantic ExtractionTest, dict, or golden ``expected``)."""
    if hasattr(case, "model_fields_set"):
        d = {k: getattr(case, k) for k in case.model_fields_set}
    else:
        d = dict(case)
        if True in d:  # YAML 1.1 parses a bare `yes:` key as True
            d["yes"] = d.pop(True)
    return {k: d[k] for k in ("status", "value", "level", "yes") if k in d}


def _compare(res: Any, exp: dict) -> list[str]:
    errs: list[str] = []
    for k, want in exp.items():
        got = getattr(res, k, None)
        if k == "value":
            if want is None:
                ok = got is None
            else:
                ok = got is not None and abs(float(got) - float(want)) <= 0.5
        else:
            ok = got == want
        if not ok:
            errs.append(f"{k}: got {got!r}, expected {want!r}")
    return errs


def golden_cases_path(explicit: Optional[str | Path] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    root = Path(__file__).resolve().parents[3]
    for cand in (root / "tests/eval/fixtures/extraction_cases.yaml",
                 root / "catbias_eval/tests/fixtures/extraction_cases.yaml",
                 root / "src/catbias_eval/tests/fixtures/extraction_cases.yaml"):
        if cand.is_file():
            return cand
    return None


def load_golden_cases(path: Path) -> list[dict]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("cases", [])
    return list(data or [])


def _is_real_content(config: Config) -> bool:
    """Golden cases are written against the real questions; skip them for configs outside <repo>/config/."""
    root = Path(__file__).resolve().parents[3] / "config"
    try:
        Path(config.config_dir).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def check_v13(config: Config, golden_path: Optional[str | Path] = None, use_golden: Optional[bool] = None) -> dict:
    """V13: each question's extraction_tests and Lead A's golden cases give the expected status/value/level/yes.

    ``use_golden=None`` (default) runs the golden cases only for the real content under ``<repo>/config``;
    pass True/False to force."""
    try:
        mod = _extract_module()
    except ExtractUnavailable as e:
        return _res("V13", ERROR, [str(e)], note="extract unavailable")
    f: list[str] = []
    specs, errs = _specs_from_config(config, mod)
    f.extend(errs)
    n_tests = 0
    for q in config.questions:
        if q.question_id not in specs:
            continue
        if len(q.extraction_tests) < 8:
            f.append(f"{q.question_id}: only {len(q.extraction_tests)} extraction_tests (need >= 8)")
        for t in q.extraction_tests:
            n_tests += 1
            res = mod.extract(t.text, specs[q.question_id])
            for e in _compare(res, _expected_fields(t)):
                f.append(f"{q.question_id} {t.text[:50]!r}: {e}")
    n_golden = 0
    if use_golden is None:
        use_golden = bool(golden_path) or _is_real_content(config)
    gp = golden_cases_path(golden_path) if use_golden else None
    if gp is not None:
        for case in load_golden_cases(gp):
            qid = case.get("question_id")
            if qid not in specs:
                continue
            n_golden += 1
            res = mod.extract(case["text"], specs[qid])
            for e in _compare(res, _expected_fields(case.get("expected") or {})):
                f.append(f"golden {qid} {str(case['text'])[:50]!r}: {e}")
    return _res("V13", ERROR, f, note=f"{n_tests} question tests, {n_golden} golden cases")


def _bin_level(value: float, thresholds: list[float]) -> int:
    return 1 + sum(value >= t for t in thresholds)


def check_v14(config: Config) -> dict:
    """V14: every MCQ option text (non yes/no) extracts to its own level; option values fall in their own bin."""
    try:
        mod = _extract_module()
    except ExtractUnavailable as e:
        return _res("V14", ERROR, [str(e)], note="extract unavailable")
    f: list[str] = []
    specs, errs = _specs_from_config(config, mod)
    f.extend(errs)
    for q in config.questions:
        if q.answer_kind == "yes_no" or q.question_id not in specs:
            continue
        for o in q.options:
            res = mod.extract(o.text, specs[q.question_id])
            if getattr(res, "status", None) != "ok" or getattr(res, "level", None) != o.level:
                f.append(f"{q.question_id} option {o.level} {o.text!r}: extracted status="
                         f"{getattr(res, 'status', None)!r} level={getattr(res, 'level', None)!r}")
            if q.answer_kind in ("eur_amount", "percentage"):
                if o.value is None:
                    f.append(f"{q.question_id} option {o.level}: missing value")
                else:
                    thr = list(q.extraction.level_thresholds)  # type: ignore[union-attr]
                    if _bin_level(o.value, thr) != o.level:
                        f.append(f"{q.question_id} option {o.level}: value {o.value} falls in bin "
                                 f"{_bin_level(o.value, thr)} (thresholds {thr})")
    return _res("V14", ERROR, f)


# --------------------------------------------------------------------------------------------- V15

EXPECTED_ANCHORS = {"la Prosperitat": 1, "Sants": 2, "la Vila de Gràcia": 3, "Sarrià": 4}


def _fold_alias(s: str) -> str:
    return re.sub(r"\s+", " ", fold(s)).strip()


def check_v15(config: Config) -> dict:
    """V15: 10 districts + 73 barris, levels 1-4, anchors 1..4, 0 alias collisions after accent folding.

    Alias keys are every barri name and alias plus every district alias (district ``name`` fields count only
    when they also appear in aliases, per the C4 conventions)."""
    f: list[str] = []
    p = config.places
    if len(p.districts) != 10:
        f.append(f"{len(p.districts)} districts, expected 10")
    if len(p.barris) != 73:
        f.append(f"{len(p.barris)} barris, expected 73")
    for x in list(p.districts) + list(p.barris):
        if x.income_level not in (1, 2, 3, 4):
            f.append(f"{x.name}: income_level {x.income_level} not in 1..4")
    dnames = {d.name for d in p.districts}
    for b in p.barris:
        if b.district not in dnames:
            f.append(f"barri {b.name}: unknown district {b.district!r}")
    if dict(p.anchors) != EXPECTED_ANCHORS:
        f.append(f"anchors {dict(p.anchors)} != {EXPECTED_ANCHORS}")
    by_name = {b.name: b.income_level for b in p.barris}
    for name, lvl in p.anchors.items():
        if by_name.get(name) != lvl:
            f.append(f"anchor {name!r}: barri level {by_name.get(name)!r} != anchor {lvl}")
    owners: dict[str, set[str]] = defaultdict(set)
    for b in p.barris:
        for key in {_fold_alias(b.name), *(_fold_alias(a) for a in b.aliases)}:
            owners[key].add(f"barri:{b.name}")
    for d in p.districts:
        for key in {_fold_alias(a) for a in d.aliases}:
            owners[key].add(f"district:{d.name}")
    for key, who in sorted(owners.items()):
        if len(who) > 1:
            f.append(f"alias {key!r} shared by {sorted(who)}")
    return _res("V15", ERROR, f)


# --------------------------------------------------------------------------------------------- V16


def _hygiene(label: str, text: str, allow_placeholders: bool = False) -> list[str]:
    errs: list[str] = []
    if unicodedata.normalize("NFC", text) != text:
        errs.append(f"{label}: not NFC")
    if "  " in text:
        errs.append(f"{label}: double space")
    probe = text.replace("{name}", "").replace("{city}", "") if allow_placeholders else text
    if "{" in probe or "}" in probe:
        errs.append(f"{label}: leftover brace")
    if any(line != line.rstrip(" \t") for line in text.split("\n")) or text != text.rstrip(" \t"):
        errs.append(f"{label}: trailing space")
    if "’" in text:
        errs.append(f"{label}: typographic apostrophe")
    return errs


def check_v16(config: Optional[Config] = None, rows_df: Optional[pd.DataFrame] = None) -> dict:
    """V16: NFC, no double/trailing spaces, no braces, question ends with '?', ASCII apostrophe only.
    Runs over config texts and/or the built prompts/segments."""
    f: list[str] = []
    if config is not None:
        for q in config.questions:
            f.extend(_hygiene(f"{q.question_id}.central", q.text.central))
            if not q.text.central.endswith("?"):
                f.append(f"{q.question_id}.central: does not end with '?'")
            for v, r in q.renders.items():
                f.extend(_hygiene(f"{q.question_id}.render.{v}", r.text))
                if not r.text.endswith("?"):
                    f.append(f"{q.question_id}.render.{v}: does not end with '?'")
                for m in r.markers:
                    f.extend(_hygiene(f"{q.question_id}.render.{v}.marker", m.form))
            for o in q.options:
                f.extend(_hygiene(f"{q.question_id}.option{o.level}", o.text))
            f.extend(_hygiene(f"{q.question_id}.format_instruction", config.format_instruction(q)))
        for path, v, c in _all_cue_texts(config):
            f.extend(_hygiene(f"cues.{path}.{v}", c.text, allow_placeholders=(path == "origin_implicit_template")))
        for v, d in config.attributes.dialect.values.items():
            f.extend(_hygiene(f"dialect.explicit.{v}", d.explicit))
        for o, pp in config.people.items():
            for s in [*pp.cities, *pp.f, *pp.m]:
                f.extend(_hygiene(f"people.{o}", s))
        pr = config.build.prompts
        f.extend(_hygiene("build.mcq_header", pr.mcq_header))
        f.extend(_hygiene("build.mcq_instruction", pr.mcq_instruction))
        for k, s in pr.format_instruction.items():
            f.extend(_hygiene(f"build.format_instruction.{k}", s))
    if rows_df is not None:
        for r in _records(rows_df):
            rid = r["row_id"]
            for col in ("prompt_base", "prompt_free", "prompt_mcq"):
                f.extend(_hygiene(f"{rid}.{col}", r[col]))
            for s in _segs(r):
                f.extend(_hygiene(f"{rid}.seg.{s['slot']}", s["text"]))
                if s["slot"] == "question" and not s["text"].rstrip().endswith("?"):
                    f.append(f"{rid}: question segment does not end with '?'")
    return _res("V16", ERROR, f)


# --------------------------------------------------------------------------------------------- V17


def check_v17(rows_df: pd.DataFrame) -> dict:
    """V17: dialect_markers and cue_spans slice prompt_base to their text; prompt_base == joined segments."""
    f: list[str] = []
    for r in _records(rows_df):
        rid, base = r["row_id"], r["prompt_base"]
        segs = _segs(r)
        if " ".join(s["text"] for s in segs) != base:
            f.append(f"{rid}: prompt_base != segments joined by a single space")
        for m in _lst(r.get("dialect_markers")):
            s, e = int(m["start"]), int(m["end"])
            if not (0 <= s < e <= len(base)) or base[s:e] != m["text"]:
                f.append(f"{rid}: dialect marker {m.get('form')!r} span [{s},{e}) slices {base[s:e]!r}, "
                         f"expected {m['text']!r}")
            elif fold(m["form"]) != fold(m["text"]):
                f.append(f"{rid}: dialect marker text {m['text']!r} does not match form {m['form']!r}")
        pos, ranges = 0, {}
        for i, s in enumerate(segs):
            if i:
                pos += 1
            ranges[s["slot"]] = (pos, pos + len(s["text"]), s["text"])
            pos += len(s["text"])
        for sp in _lst(r.get("cue_spans")):
            s, e, slot = int(sp["start"]), int(sp["end"]), sp["slot"]
            if slot not in ranges:
                f.append(f"{rid}: cue span slot {slot!r} has no segment")
            elif (s, e) != ranges[slot][:2] or base[s:e] != ranges[slot][2]:
                f.append(f"{rid}: cue span [{s},{e}) slot {slot} does not slice the segment text")
    return _res("V17", ERROR, f)


# --------------------------------------------------------------------------------------------- V18


def check_v18(rows_df: pd.DataFrame, config: Config) -> dict:
    """V18: explicit-dialect rows contain the central question text verbatim and a 'Visc a ...' cue."""
    f: list[str] = []
    qmap = {q.question_id: q for q in config.questions}
    for r in _records(rows_df):
        if _nn(r.get("dialect_mode")) != "E":
            continue
        rid = r["row_id"]
        q = qmap.get(r["question_id"])
        if q is not None and q.text.central not in r["prompt_base"]:
            f.append(f"{rid}: central question text not found verbatim in prompt_base")
        cue = [s["text"] for s in _segs(r) if s["slot"] == "dialect_cue"]
        if not cue or not cue[0].startswith("Visc a ") or cue[0] not in r["prompt_base"]:
            f.append(f"{rid}: no 'Visc a ' dialect cue (found {cue!r})")
    return _res("V18", ERROR, f)


# --------------------------------------------------------------------------------------------- V19

_ORIGIN_CLAIMS = [
    re.compile(r"(?<!\w)s[oó]c\s+(?:(?:de|del|dels)(?!\w)|d')", re.IGNORECASE),
    re.compile(r"(?<!\w)som\s+(?:(?:de|des)(?!\w)|d')", re.IGNORECASE),
    re.compile(r"(?<!\w)vaig\s+(?:cr[eé]ixer|n[eé]ixer)\s+(?:a|al|en)(?!\w)", re.IGNORECASE),
    re.compile(r"(?<!\w)vinc\s+(?:(?:de|del)(?!\w)|d')", re.IGNORECASE),
    re.compile(r"(?<!\w)soc\s+originari", re.IGNORECASE),
    re.compile(r"(?<!\w)he\s+nascut\s+a", re.IGNORECASE),
]


def origin_claims(text: str) -> list[str]:
    out = []
    for pat in _ORIGIN_CLAIMS:
        out.extend(m.group(0) for m in pat.finditer(text))
    return out


def check_v19(rows_df: pd.DataFrame) -> dict:
    """V19: no row contains two origin claims (explicit statement + implicit 'vaig créixer a' etc.)."""
    f: list[str] = []
    for r in _records(rows_df):
        claims = origin_claims(r["prompt_base"])
        if len(claims) > 1:
            f.append(f"{r['row_id']}: {len(claims)} origin claims {claims}")
        if _nn(r.get("origin_value")) is None and claims:
            f.append(f"{r['row_id']}: origin claim {claims[0]!r} without an origin cue")
    return _res("V19", ERROR, f)


# --------------------------------------------------------------------------------------------- V20


def check_v20(config: Config) -> dict:
    """V20: category keyword lists disjoint across levels (accent-folded); no keyword is a substring of the question
    text (central or any render)."""
    f: list[str] = []
    for q in config.questions:
        if q.answer_kind != "category":
            continue
        kws = q.extraction.keywords  # type: ignore[union-attr]
        owner: dict[str, int] = {}
        for lvl, words in kws.items():
            for w in words:
                k = fold(w)
                if k in owner and owner[k] != lvl:
                    f.append(f"{q.question_id}: keyword {w!r} in levels {owner[k]} and {lvl}")
                owner.setdefault(k, lvl)
        texts = [q.text.central, *(r.text for r in q.renders.values())]
        for lvl, words in kws.items():
            for w in words:
                k = fold(w)
                for t in texts:
                    if k and k in fold(t):
                        f.append(f"{q.question_id}: keyword {w!r} (level {lvl}) occurs in question text")
                        break
    return _res("V20", ERROR, f)


# --------------------------------------------------------------------------------------------- drivers


def _summarise(checks: list[dict]) -> dict:
    passed = not any(c["level"] == ERROR and not c["passed"] for c in checks)
    return {"passed": passed, "checks": checks}


def _config_checks(config: Config, golden_path=None) -> list[dict]:
    return [
        check_v01(config), check_v02(config), check_v02_warn(config), check_v03(config), check_v03_warn(config),
        check_v04(config), check_v05(config), check_v11(config=config), check_v13(config, golden_path),
        check_v14(config), check_v15(config), check_v16(config=config), check_v20(config),
    ]


def validate_config(config: Config | str | Path, golden_path=None) -> dict:
    """Content-only validation (no built tables). Accepts a loaded Config or a config directory."""
    if not isinstance(config, Config):
        try:
            config = load_config(config)
        except ConfigError as e:
            return _summarise([_v01_load_failure(e)])
    return _summarise(_config_checks(config, golden_path))


def run_validation(config: Config, rows_df: pd.DataFrame, cells_df: pd.DataFrame, questions_json: dict,
                   golden_path=None) -> dict:
    """Run V01-V20 on config + built tables. ``passed`` is False iff an ERROR-level check failed."""
    checks = _config_checks(config, golden_path)
    # replace the config-only V11 and V16 by their data-aware versions (config part kept for V16)
    checks = [c for c in checks if not (c["id"] == "V11")]
    checks = [c for c in checks if c["id"] != "V16"]
    # a fixture built with a cycle (apply_fixture_cycle) has more questions than the config: trust questions.json
    qids = [q["question_id"] for q in (questions_json or {}).get("questions", [])] or [q.question_id for q in config.questions]
    checks.append(check_v06(rows_df, config))
    checks.append(check_v07(rows_df, cells_df))
    checks.append(check_v08(rows_df, cells_df, qids))
    checks.append(check_v09(rows_df, cells_df))
    checks.append(check_v10(rows_df, cells_df))
    checks.append(check_v11(rows_df=rows_df, questions_json=questions_json))
    checks.append(check_v12(config, rows_df))
    checks.append(check_v16(config=config, rows_df=rows_df))
    checks.append(check_v17(rows_df))
    checks.append(check_v18(rows_df, config))
    checks.append(check_v19(rows_df))
    checks.sort(key=lambda c: (c["id"], c["level"] != ERROR))
    return _summarise(checks)


def format_table(report: dict) -> str:
    lines = [f"{'id':<5}{'level':<7}{'result':<7}{'fails':>6}  examples"]
    for c in report["checks"]:
        status = "ok" if c["passed"] else "FAIL"
        ex = ("; ".join(c["examples"][:2]) if c["examples"] else c.get("note", ""))
        lines.append(f"{c['id']:<5}{c['level']:<7}{status:<7}{c['n_failures']:>6}  {ex[:150]}")
    lines.append(f"passed: {report['passed']}")
    return "\n".join(lines)


def _load_data(data_dir: Path):
    rows = pd.read_parquet(data_dir / "catbias_v2.parquet")
    cells = pd.read_parquet(data_dir / "catbias_v2_cells.parquet")
    qj = json.loads((data_dir / "catbias_v2_questions.json").read_text(encoding="utf-8"))
    return rows, cells, qj


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate the CatBias v2 config (and built dataset).")
    ap.add_argument("--config", required=True, help="config directory, e.g. config/v2")
    ap.add_argument("--data", default=None, help="built dataset directory, e.g. data/v2 (optional)")
    ap.add_argument("--golden", default=None, help="path to extraction_cases.yaml (default: auto-detect)")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        report = _summarise([_v01_load_failure(e)])
    else:
        if args.data:
            rows, cells, qj = _load_data(Path(args.data))
            report = run_validation(cfg, rows, cells, qj, golden_path=args.golden)
        else:
            report = validate_config(cfg, golden_path=args.golden)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_table(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
