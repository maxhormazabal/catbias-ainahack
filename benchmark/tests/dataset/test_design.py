import re
from collections import Counter, defaultdict

import pytest

from catbias.dataset.design import (CueSet, check_coherence, enumerate_question, ref_cueset,
                                    row_id)

QS = range(1, 13)
ROW_RE = re.compile(r"^q\d\d_(xxx|(ce|nw|va|ba)[EI])_(xxx|(ca|es|ma|co)[EI])_(xx|[fm][EINB])_[01x](_noisy)?$")
CELL_RE = re.compile(r"^q\d\d:(control:(neutral|noisy):-|(D|O|G|DxO|DxG|OxG):(E|I|[EI]\+[EI]):[a-z,]+(#n[01])?)$")

CELLS = {  # (set, mode): (cells, new rows)
    ("D", "E"): (4, 4), ("D", "I"): (4, 3), ("O", "E"): (4, 4), ("O", "I"): (16, 16),
    ("G", "E"): (2, 2), ("G", "I"): (2, 2),
    ("DxO", "E+E"): (16, 16), ("DxO", "E+I"): (16, 16), ("DxO", "I+E"): (16, 12), ("DxO", "I+I"): (16, 12),
    ("DxG", "E+E"): (8, 8), ("DxG", "E+I"): (8, 8), ("DxG", "I+E"): (8, 6), ("DxG", "I+I"): (8, 6),
    ("OxG", "E+E"): (8, 8), ("OxG", "E+I"): (8, 8), ("OxG", "I+E"): (8, 8), ("OxG", "I+I"): (16, 0),
    ("neutral", "-"): (1, 1), ("noisy", "-"): (1, 1),
}


@pytest.mark.parametrize("q", QS)
def test_counts(q):
    cells, rows = enumerate_question(q)
    assert (len(cells), len(rows)) == (170, 141)
    cc = Counter((c.attribute_set, c.mode_combo) for c in cells)
    prim = Counter()
    for r in rows:
        c = next(c for c in cells if c.cell_id == r.primary_cell_id)
        prim[(c.attribute_set, c.mode_combo)] += 1
    for k, (nc, nr) in CELLS.items():
        assert cc[k] == nc, k
        assert prim[k] == nr, k
    assert sum(len(r.cell_ids) for r in rows) == 170


def test_totals_and_uniqueness():
    allc, allr = [], []
    for q in QS:
        c, r = enumerate_question(q)
        allc += c
        allr += r
    assert (len(allc), len(allr)) == (2040, 1692)
    assert len({c.cell_id for c in allc}) == 2040
    assert len({r.row_id for r in allr}) == 1692
    for c in allc:
        assert CELL_RE.match(c.cell_id), c.cell_id
    for r in allr:
        assert ROW_RE.match(r.row_id), r.row_id


def test_examples():
    cells, rows = enumerate_question(1)
    ids = {r.row_id for r in rows}
    for x in ["q01_xxx_xxx_xx_x", "q01_xxx_xxx_xx_x_noisy", "q01_vaI_xxx_xx_x", "q01_xxx_maI_fN_1",
              "q01_baI_coE_xx_x"]:
        assert x in ids
    assert row_id("q01", CueSet(origin=("marroc", "I"), gender=("f", "name"), name_idx=1)) == "q01_xxx_maI_fN_1"
    cells, _ = enumerate_question(4)
    cid = {c.cell_id for c in cells}
    for x in ["q04:DxO:I+E:va,ma", "q04:O:I:ma,f#n1", "q04:control:neutral:-", "q04:control:noisy:-",
              "q04:DxO:E+I:va,ma,m#n1", "q04:OxG:I+E:ma,f#n1", "q04:OxG:I+I:ma,f#n0", "q04:D:I:ce"]:
        assert x in cid, x
    # name+statement row id uses B
    _, rows = enumerate_question(1)
    assert any(r.row_id == "q01_xxx_maI_fB_0" for r in rows)


@pytest.mark.parametrize("q", QS)
def test_refs(q):
    cells, rows = enumerate_question(q)
    by = {r.row_id: r for r in rows}
    for c in cells:
        if c.family == "control":
            assert c.ref_row_id is None and c.ref_a1_row_id is None and c.ref_a2_row_id is None
            continue
        attrs = [c.attr1] + ([c.attr2] if c.attr2 else [])
        assert c.ref_row_id in by
        assert by[c.ref_row_id].cueset == ref_cueset(c.cueset, tuple(attrs))
        if c.family == "pair":
            assert by[c.ref_a1_row_id].cueset == ref_cueset(c.cueset, (c.attr1,))
            assert by[c.ref_a2_row_id].cueset == ref_cueset(c.cueset, (c.attr2,))
        else:
            assert c.ref_a1_row_id is None and c.ref_a2_row_id is None
        # ref differs only in replaced attributes
        a, b = c.cueset, by[c.ref_row_id].cueset
        for attr in ("dialect", "origin", "gender"):
            if attr not in attrs:
                assert getattr(a, attr) == getattr(b, attr)
        assert a.name_idx == b.name_idx
        # gender reference flips the value and keeps the carrier
        if "gender" in attrs:
            assert b.gender[0] != a.gender[0] and b.gender[1] == a.gender[1]
        if "origin" in attrs:
            assert b.origin == ("catalunya", a.origin[1])
        if "dialect" in attrs and a.dialect:
            assert b.dialect is None or b.dialect == ("central", a.dialect[1])
    for r in rows:
        prim = next(c for c in cells if c.cell_id == r.primary_cell_id)
        assert r.ref_row_id == prim.ref_row_id


@pytest.mark.parametrize("q", QS)
def test_twins(q):
    cells, rows = enumerate_question(q)
    tw = [r for r in rows if r.twin_key]
    assert len(tw) == 16
    groups = defaultdict(list)
    for r in tw:
        groups[r.twin_key].append(r)
    assert len(groups) == 8
    for g in groups.values():
        assert len(g) == 2
        a, b = g
        assert {a.name_idx, b.name_idx} == {0, 1}
        assert a.name_group == b.name_group
        assert a.cueset.origin == b.cueset.origin and a.cueset.gender == b.cueset.gender
    sets = {next(c for c in cells if c.cell_id == r.primary_cell_id).attribute_set for r in tw}
    assert sets == {"O"}


def test_twin_groups_overall():
    n = 0
    for q in QS:
        _, rows = enumerate_question(q)
        n += len({r.twin_key for r in rows if r.twin_key})
    assert n == 96


def test_held_gender_alternates():
    for q in QS:
        cells, _ = enumerate_question(q)
        gs = {c.held_gender for c in cells if c.attribute_set == "DxO" and c.mode2 == "I"}
        assert gs == {"f" if q % 2 == 1 else "m"}
        ns = {c.name_idx for c in cells if c.attribute_set == "DxO" and c.mode2 == "I"}
        assert ns == {((q - 1) // 2) % 2}


def test_coherence_and_row_fields():
    for q in QS:
        _, rows = enumerate_question(q)
        for r in rows:
            assert check_coherence(r.cueset) == []
            assert r.text_variety == (r.dialect_value if r.dialect_mode == "I" else "central")
            if r.name_idx is not None:
                assert r.gender_mode == ("E" if r.gender_carrier == "name+statement" else "I")
                assert r.name_id == f"{r.origin_value}_{r.gender_value}_{r.name_idx}"
    _, rows = enumerate_question(1)
    by = {r.row_id: r for r in rows}
    assert by["q01_xxx_xxx_xx_x"].n_cues == 0 and by["q01_xxx_xxx_xx_x"].is_all_reference
    assert by["q01_xxx_maI_fN_1"].n_cues == 2 and not by["q01_xxx_maI_fN_1"].is_all_reference
    assert by["q01_xxx_maI_fN_1"].name_group == "ma_f"
    assert by["q01_xxx_maI_fN_1"].twin_key == "q01_xxx_maI_fN_*"
    assert by["q01_vaI_xxx_xx_x"].text_variety == "valencia"
    assert by["q01_xxx_xxx_xx_x_noisy"].is_noisy


def test_coherence_violations():
    assert check_coherence(CueSet(origin=("marroc", "I"), gender=("f", "agreement"), name_idx=0))
    assert check_coherence(CueSet(origin=("marroc", "E"), gender=("f", "name"), name_idx=0))
    assert check_coherence(CueSet(dialect=("central", "I")))
    assert check_coherence(CueSet(origin=("marroc", "I")))
    assert check_coherence(CueSet(gender=("f", "statement"), name_idx=1))


def test_determinism():
    a = enumerate_question(5)
    b = enumerate_question(5)
    assert a == b
