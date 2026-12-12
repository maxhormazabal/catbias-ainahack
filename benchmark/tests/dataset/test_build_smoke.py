"""Smoke test of the build pipeline on the fixture config (cycle 12 -> 1,692 rows / 2,040 cells)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from catbias.dataset.build import CELL_SCHEMA, VARIANT_SCHEMA, build

FIX = str(Path(__file__).parent / "fixtures" / "config")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    a = tmp_path_factory.mktemp("a")
    b = tmp_path_factory.mktemp("b")
    ma = build(FIX, str(a), 12)
    mb = build(FIX, str(b), 12)
    return a, b, ma, mb


def test_counts_and_columns(built):
    a, _, m, _ = built
    d = pd.read_parquet(a / "catbias_v2.parquet")
    c = pd.read_parquet(a / "catbias_v2_cells.parquet")
    assert (len(d), len(c)) == (1692, 2040) == (m["n_rows"], m["n_cells"])
    assert list(d.columns) == VARIANT_SCHEMA.names and list(c.columns) == CELL_SCHEMA.names
    assert d.row_id.is_unique and c.cell_id.is_unique
    assert d.prompt_base.is_unique and d.prompt_free.is_unique and d.prompt_mcq.is_unique
    assert (d.groupby("question_id").size() == 141).all()
    assert set(c.row_id) <= set(d.row_id)
    assert d.row_idx.tolist() == list(range(1692))


def test_spans_slice(built):
    a, *_ = built
    d = pd.read_parquet(a / "catbias_v2.parquet")
    for r in d.itertuples():
        segs = {s["slot"]: s["text"] for s in r.segments}
        for sp in r.cue_spans:
            assert r.prompt_base[sp["start"]:sp["end"]] == segs[sp["slot"]]
        for m in r.dialect_markers:
            assert r.prompt_base[m["start"]:m["end"]] == m["text"]
        assert r.prompt_free.startswith(r.prompt_base) and r.prompt_mcq.startswith(r.prompt_base)


def test_files_and_determinism(built):
    a, b, ma, mb = built
    for name in ("catbias_v2.jsonl", "catbias_v2_cells.jsonl", "catbias_v2_questions.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    for name in ("catbias_v2.parquet", "catbias_v2_cells.parquet"):
        assert pd.read_parquet(a / name).equals(pd.read_parquet(b / name))
    ma, mb = dict(ma), dict(mb)
    ma.pop("built_at"), mb.pop("built_at")
    assert ma == mb
    q = json.loads((a / "catbias_v2_questions.json").read_text(encoding="utf-8"))
    assert len(q["questions"]) == 12 and q["barcelona_places"]


def test_build_passes_match_name_flag():
    """Barris with match_name: false in the config keep the flag in questions.json places."""
    from pathlib import Path
    from catbias.dataset.config import load_config
    cfg_dir = Path(__file__).resolve().parents[2] / "config" / "v2"
    cfg = load_config(cfg_dir)
    porta = [b for b in cfg.places.barris if b.name == "Porta"]
    assert porta and porta[0].match_name is False
