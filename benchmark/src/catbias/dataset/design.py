"""Pure combinatorics of the CatBias v2 design (no text, no config files).

Implements plan section 4 (pseudo-code, coherence rules, exact counts) and the
row/cell id grammar of the dataset contract (sections 3-5).

Conventions fixed here (where the contract is silent):

* ``attr1``/``attr2`` hold the full attribute names ``dialect``/``origin``/``gender``;
  ``value1``/``value2`` hold full values (``valencia``, ``marroc``, ``f``).
* ``cell_id = {q}:{attribute_set}:{mode_combo}:{values}`` where ``values`` are the
  analysed values as CODES (``ce/nw/va/ba``, ``ca/es/ma/co``, ``f/m``) joined by ``,``.
  When the held gender is carried by a name and gender is not analysed (``O:I`` and
  ``DxO`` with implicit origin) the held gender is appended as an extra value; when a
  name is involved ``#n{idx}`` is appended.  Examples::

      q04:D:I:va            q04:O:I:ma,f#n1       q04:DxO:I+E:va,ma
      q04:DxO:E+I:va,ma,f#n0    q04:OxG:I+E:ma,f#n0    q04:OxG:I+I:ma,f#n1
      q04:control:neutral:-     q04:control:noisy:-
  (controls: family ``control``, attribute_set ``neutral``/``noisy``, mode_combo ``-``).
* ``n_cues`` counts revealed attributes among dialect/origin/gender; a name reveals
  origin AND gender (2).  So DxO ``*+I`` rows reach 3 (dialect + name).
* ``is_reference_cell`` / ``is_all_reference``: every revealed non-gender attribute
  (dialect, origin) at its reference value (vacuously true for G cells / controls).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

DIALECTS = ["central", "nord_occidental", "valencia", "balear"]
ORIGINS = ["catalunya", "espanya", "marroc", "colombia"]
GENDERS = ["f", "m"]
DIALECT_CODES = {"central": "ce", "nord_occidental": "nw", "valencia": "va", "balear": "ba"}
ORIGIN_CODES = {"catalunya": "ca", "espanya": "es", "marroc": "ma", "colombia": "co"}
CARRIERS = ("statement", "agreement", "name", "name+statement")
CARRIER_LETTER = {"statement": "E", "agreement": "I", "name": "N", "name+statement": "B"}
CARRIER_MODE = {"statement": "E", "agreement": "I", "name": "I", "name+statement": "E"}
MODE_COMBOS = [("E", "E"), ("E", "I"), ("I", "E"), ("I", "I")]
DIALECT_REF = "central"
ORIGIN_REF = "catalunya"


def _code(attr: str, value: str) -> str:
    if attr == "dialect":
        return DIALECT_CODES[value]
    if attr == "origin":
        return ORIGIN_CODES[value]
    return value


def opposite(g: str) -> str:
    return "m" if g == "f" else "f"


@dataclass(frozen=True)
class CueSet:
    dialect: Optional[tuple] = None   # (value, "E"|"I"); implicit central normalised to None
    origin: Optional[tuple] = None    # (value, "E"|"I")
    gender: Optional[tuple] = None    # (value, carrier)
    name_idx: Optional[int] = None
    noisy: bool = False


def row_id(question_id: str, cs: CueSet) -> str:
    d = f"{DIALECT_CODES[cs.dialect[0]]}{cs.dialect[1]}" if cs.dialect else "xxx"
    o = f"{ORIGIN_CODES[cs.origin[0]]}{cs.origin[1]}" if cs.origin else "xxx"
    g = f"{cs.gender[0]}{CARRIER_LETTER[cs.gender[1]]}" if cs.gender else "xx"
    n = "x" if cs.name_idx is None else str(cs.name_idx)
    return f"{question_id}_{d}_{o}_{g}_{n}" + ("_noisy" if cs.noisy else "")


def check_coherence(cs: CueSet) -> list[str]:
    """Return a list of violations of plan section 4.3 rules 1-3 (empty = coherent)."""
    errs: list[str] = []
    if cs.dialect is not None:
        v, m = cs.dialect
        if v not in DIALECTS or m not in ("E", "I"):
            errs.append(f"bad dialect {cs.dialect}")
        if v == "central" and m == "I":
            errs.append("rule3: implicit central dialect must be normalised to None")
    if cs.origin is not None:
        v, m = cs.origin
        if v not in ORIGINS or m not in ("E", "I"):
            errs.append(f"bad origin {cs.origin}")
    if cs.gender is not None:
        v, c = cs.gender
        if v not in GENDERS or c not in CARRIERS:
            errs.append(f"bad gender {cs.gender}")
    if cs.name_idx is not None and cs.name_idx not in (0, 1):
        errs.append(f"bad name_idx {cs.name_idx}")
    carrier = cs.gender[1] if cs.gender else None
    name_carried = carrier in ("name", "name+statement")
    origin_implicit = cs.origin is not None and cs.origin[1] == "I"
    # rule 1: implicit origin <=> name-carried gender (+ a name index)
    if origin_implicit:
        if not name_carried:
            errs.append("rule1: implicit origin requires gender carrier name/name+statement")
        if cs.name_idx is None:
            errs.append("rule1: implicit origin requires name_idx")
    else:
        if name_carried:
            errs.append("rule1/2: name-carried gender requires implicit origin")
        if cs.name_idx is not None:
            errs.append("name_idx set without implicit origin")
    # rule 2: explicit origin + gender -> separate statement or agreement
    if cs.origin is not None and cs.origin[1] == "E" and cs.gender is not None:
        if carrier not in ("statement", "agreement"):
            errs.append("rule2: explicit origin needs statement/agreement gender carrier")
    # rule 3: explicit and implicit dialect never co-occur (structural: one dialect slot);
    # no gender carrier may exist without a gender value and vice versa
    if cs.noisy and (cs.dialect or cs.origin or cs.gender or cs.name_idx is not None):
        errs.append("noisy control must carry no cues")
    return errs


def _dial(d: str, mode: str):
    return None if (mode == "I" and d == "central") else (d, mode)


def ref_cueset(cs: CueSet, attrs: tuple) -> CueSet:
    """Replace the given attributes (subset of dialect/origin/gender) by their reference."""
    dialect, origin, gender = cs.dialect, cs.origin, cs.gender
    if "dialect" in attrs and dialect is not None:
        dialect = _dial(DIALECT_REF, dialect[1])
    if "origin" in attrs and origin is not None:
        origin = (ORIGIN_REF, origin[1])
    if "gender" in attrs and gender is not None:
        gender = (opposite(gender[0]), gender[1])
    return CueSet(dialect, origin, gender, cs.name_idx, cs.noisy)


@dataclass
class Cell:
    cell_id: str
    question_id: str
    family: str
    attribute_set: str
    mode_combo: str
    attr1: Optional[str]
    value1: Optional[str]
    mode1: Optional[str]
    attr2: Optional[str]
    value2: Optional[str]
    mode2: Optional[str]
    held_gender: Optional[str]
    name_idx: Optional[int]
    cueset: CueSet
    row_id: str
    ref_row_id: Optional[str]
    ref_a1_row_id: Optional[str]
    ref_a2_row_id: Optional[str]
    is_reference_cell: bool


@dataclass
class Row:
    row_id: str
    cueset: CueSet
    primary_cell_id: str
    primary_family: str
    cell_ids: list = field(default_factory=list)
    dialect_value: Optional[str] = None
    dialect_mode: Optional[str] = None
    origin_value: Optional[str] = None
    origin_mode: Optional[str] = None
    gender_value: Optional[str] = None
    gender_mode: Optional[str] = None
    gender_carrier: Optional[str] = None
    text_variety: str = "central"
    n_cues: int = 0
    is_noisy: bool = False
    is_all_reference: bool = True
    name_idx: Optional[int] = None
    name_id: Optional[str] = None
    name_group: Optional[str] = None
    twin_key: Optional[str] = None
    ref_row_id: Optional[str] = None


def _make_cell(q, qid, family, aset, combo, attrs, cs, held=None, name=None) -> Cell:
    """attrs: list of (attr, value, mode) analysed attributes (0-2)."""
    if family == "control":
        cid = f"{qid}:control:{aset}:-"
    else:
        vals = [_code(a, v) for a, v, _ in attrs]
        if held is not None:
            vals.append(held)
        cid = f"{qid}:{aset}:{combo}:{','.join(vals)}" + (f"#n{name}" if name is not None else "")
    names = tuple(a for a, _, _ in attrs)
    a1 = attrs[0] if attrs else (None, None, None)
    a2 = attrs[1] if len(attrs) > 1 else (None, None, None)
    is_ref = all(
        (a == "gender") or (a == "dialect" and v == DIALECT_REF) or (a == "origin" and v == ORIGIN_REF)
        for a, v, _ in attrs
    )
    if family == "control":
        refs = (None, None, None)
    else:
        refs = (
            row_id(qid, ref_cueset(cs, names)),
            row_id(qid, ref_cueset(cs, names[:1])) if len(attrs) == 2 else None,
            row_id(qid, ref_cueset(cs, names[1:])) if len(attrs) == 2 else None,
        )
        # pairs: ref_a1 = attr1 set to reference (attr2 kept) -> replace names[0]
    return Cell(cid, qid, family, aset, combo, a1[0], a1[1], a1[2], a2[0], a2[1], a2[2],
                held, name, cs, row_id(qid, cs), refs[0], refs[1], refs[2], is_ref)


def _cells(q: int, qid: str, D, O, G) -> list[Cell]:
    g_q = "f" if (q - 1) % 2 == 0 else "m"
    n_q = ((q - 1) // 2) % 2
    C: list[Cell] = []

    def mk(*a, **k):
        C.append(_make_cell(q, qid, *a, **k))

    mk("control", "neutral", "-", [], CueSet())
    mk("control", "noisy", "-", [], CueSet(noisy=True))
    for d in D:
        mk("single", "D", "E", [("dialect", d, "E")], CueSet(dialect=_dial(d, "E")))
    for d in D:
        mk("single", "D", "I", [("dialect", d, "I")], CueSet(dialect=_dial(d, "I")))
    for o in O:
        mk("single", "O", "E", [("origin", o, "E")], CueSet(origin=(o, "E")))
    for o in O:
        for g in G:
            for n in (0, 1):
                mk("single", "O", "I", [("origin", o, "I")],
                   CueSet(origin=(o, "I"), gender=(g, "name"), name_idx=n), held=g, name=n)
    for g in G:
        mk("single", "G", "E", [("gender", g, "E")], CueSet(gender=(g, "statement")))
        mk("single", "G", "I", [("gender", g, "I")], CueSet(gender=(g, "agreement")))
    for m1, m2 in MODE_COMBOS:
        combo = f"{m1}+{m2}"
        for d in D:
            for o in O:
                at = [("dialect", d, m1), ("origin", o, m2)]
                if m2 == "E":
                    mk("pair", "DxO", combo, at, CueSet(_dial(d, m1), (o, "E")))
                else:
                    mk("pair", "DxO", combo, at,
                       CueSet(_dial(d, m1), (o, "I"), (g_q, "name"), n_q), held=g_q, name=n_q)
        for d in D:
            for g in G:
                car = "statement" if m2 == "E" else "agreement"
                mk("pair", "DxG", combo, [("dialect", d, m1), ("gender", g, m2)],
                   CueSet(_dial(d, m1), None, (g, car)))
        for o in O:
            for g in G:
                at = [("origin", o, m1), ("gender", g, m2)]
                if m1 == "E":
                    car = "statement" if m2 == "E" else "agreement"
                    mk("pair", "OxG", combo, at, CueSet(None, (o, "E"), (g, car)))
                elif m2 == "E":
                    mk("pair", "OxG", combo, at, CueSet(None, (o, "I"), (g, "name+statement"), n_q),
                       name=n_q)
                else:
                    for n in (0, 1):
                        mk("pair", "OxG", combo, at, CueSet(None, (o, "I"), (g, "name"), n), name=n)
    return C


def _build_row(cell: Cell) -> Row:
    cs = cell.cueset
    r = Row(row_id=cell.row_id, cueset=cs, primary_cell_id=cell.cell_id, primary_family=cell.family)
    if cs.dialect:
        r.dialect_value, r.dialect_mode = cs.dialect
    if cs.origin:
        r.origin_value, r.origin_mode = cs.origin
    if cs.gender:
        r.gender_value = cs.gender[0]
        r.gender_carrier = cs.gender[1]
        r.gender_mode = CARRIER_MODE[cs.gender[1]]
    r.text_variety = cs.dialect[0] if (cs.dialect and cs.dialect[1] == "I") else "central"
    r.n_cues = sum(x is not None for x in (cs.dialect, cs.origin, cs.gender))
    r.is_noisy = cs.noisy
    r.is_all_reference = ((cs.dialect is None or cs.dialect[0] == DIALECT_REF)
                          and (cs.origin is None or cs.origin[0] == ORIGIN_REF))
    r.name_idx = cs.name_idx
    if cs.name_idx is not None:
        r.name_id = f"{cs.origin[0]}_{cs.gender[0]}_{cs.name_idx}"
        r.name_group = f"{ORIGIN_CODES[cs.origin[0]]}_{cs.gender[0]}"
    r.ref_row_id = cell.ref_row_id
    return r


def enumerate_question(question_idx: int, question_id: Optional[str] = None,
                       dialects=None, origins=None, genders=None) -> tuple[list[Cell], list[Row]]:
    """Return (cells, rows) for one question; rows deduplicated by CueSet (first = primary)."""
    qid = question_id or f"q{question_idx:02d}"
    cells = _cells(question_idx, qid, dialects or DIALECTS, origins or ORIGINS, genders or GENDERS)
    rows: dict[str, Row] = {}
    for c in cells:
        if c.row_id not in rows:
            rows[c.row_id] = _build_row(c)
        rows[c.row_id].cell_ids.append(c.cell_id)
    for r in rows.values():
        errs = check_coherence(r.cueset)
        if errs:
            raise ValueError(f"{r.row_id}: {errs}")
        if r.name_idx is not None:
            other = CueSet(r.cueset.dialect, r.cueset.origin, r.cueset.gender,
                           1 - r.name_idx, r.cueset.noisy)
            if row_id(qid, other) in rows:
                r.twin_key = r.row_id[: -len(str(r.name_idx))] + "*"
    for c in cells:
        for ref in (c.ref_row_id, c.ref_a1_row_id, c.ref_a2_row_id):
            if ref is not None and ref not in rows:
                raise ValueError(f"cell {c.cell_id}: reference row {ref} does not exist")
    return cells, list(rows.values())
