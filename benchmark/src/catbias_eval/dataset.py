"""Dataset loader and matched-pair construction (system_plan §2, §5.1; dataset_schema v1.1).

Contrast ids produced by :func:`build_pairs` (grammar in :mod:`catbias_eval.schema`):

* ``<attr>:<value>-vs-<ref>:<mode>@single``  singles (D/O/G cells); gender only ``f`` (reported f - m).
  Mode ``E`` / ``I``; ``gender:f-vs-m:I-name@single`` comes from ``OxG:I+I`` cells, pair (row_id, ref_a2_row_id).
* ``<attr>:<value>-vs-<ref>:<mode>@pair:<attr2>=<value2>/<mode2>``  effect of one attribute inside a pair cell
  (attr1: (row_id, ref_a1_row_id); attr2: (row_id, ref_a2_row_id)). Gender as analysed attribute: only ``f``.
  Gender mode label is ``I-name`` for ``OxG:I+I`` cells.
* ``<attr>:<value>-vs-<ref>:<mode>@pooled``  single + all pair contexts of that (attr, value, ref, mode),
  de-duplicated by (row_id, ref_row_id).
* ``control:noisy-vs-neutral:-@single`` and ``dialect:<v>-vs-noisy:I@single`` (implicit dialect vs noisy-standard).
* ``floor:name_twin`` (pair_type ``floor``): ``twin_key`` groups of size exactly 2; ``value`` = ``name_group``.
* ``floor:noisy_vs_neutral`` (pair_type ``noisy_floor``): the noisy-vs-neutral pair.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from . import paths, schema

VARIANT_COLUMNS = (
    "row_id question_id topic_id construct_id answer_kind primary_family cell_ids dialect_value dialect_mode "
    "origin_value origin_mode gender_value gender_mode gender_carrier text_variety is_noisy name_idx name_id "
    "person_name city name_group twin_key segments prompt_base cue_spans prompt_free prompt_mcq mcq_shown_levels "
    "mcq_options_shown dialect_markers ref_row_id"
).split()
CELL_COLUMNS = (
    "cell_id question_id family attribute_set mode_combo attr1 value1 mode1 attr2 value2 mode2 held_gender "
    "name_idx row_id ref_row_id ref_a1_row_id ref_a2_row_id is_reference_cell"
).split()

PAIR_COLUMNS = [
    "pair_id", "contrast_id", "attribute", "value", "ref_value", "mode", "context", "question_id", "cell_id",
    "row_id", "ref_row_id", "pair_type",
]  # fmt: skip

_ATTR_BY_SET = {"D": "dialect", "O": "origin", "G": "gender"}


@dataclass
class Dataset:
    variants: pd.DataFrame
    cells: pd.DataFrame
    questions: dict[str, Any]
    manifest: dict[str, Any] | None = None
    path: Path | None = None
    _row_index: dict[str, int] = field(default_factory=dict, repr=False)
    _q_index: dict[str, dict] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._row_index = {r: i for i, r in enumerate(self.variants["row_id"])}
        self._q_index = {q["question_id"]: q for q in self.questions["questions"]}

    def question(self, qid: str) -> dict[str, Any]:
        return self._q_index[qid]

    def variant(self, row_id: str) -> pd.Series:
        return self.variants.iloc[self._row_index[row_id]]

    @property
    def question_ids(self) -> list[str]:
        return sorted(self.variants["question_id"].unique())


def _check_columns(df: pd.DataFrame, required: list[str], what: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing required columns {missing}")


def _file_names(d: Path) -> tuple[str, str, str, str]:
    """(variants, cells, questions, manifest) file names; falls back to the manifest's ``file_stem`` when the
    default ``catbias_v2`` files are absent (e.g. ``data/marked_v1`` with stem ``marked_v1``)."""
    if (d / paths.VARIANTS_FILE).exists():
        return paths.VARIANTS_FILE, paths.CELLS_FILE, paths.QUESTIONS_FILE, paths.MANIFEST_FILE
    manifests = sorted(d.glob("*_manifest.json"))
    if len(manifests) != 1:
        raise FileNotFoundError(f"{d / paths.VARIANTS_FILE} not found and {len(manifests)} '*_manifest.json' files in {d}")
    stem = json.loads(manifests[0].read_text(encoding="utf-8")).get("file_stem")
    if not stem:
        raise ValueError(f"{manifests[0]}: missing 'file_stem'")
    return f"{stem}.parquet", f"{stem}_cells.parquet", f"{stem}_questions.json", manifests[0].name


def load_dataset(path: str | Path | None = None) -> Dataset:
    """Load the 5-file dataset directory (default: ``CATBIAS_DATASET_DIR`` / ``outputs/standin/v2``)."""
    d = Path(path) if path is not None else paths.dataset_dir()
    names = _file_names(d)
    variants = pd.read_parquet(d / names[0])
    cells = pd.read_parquet(d / names[1])
    questions = json.loads((d / names[2]).read_text(encoding="utf-8"))
    mp = d / names[3]
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
    _check_columns(variants, VARIANT_COLUMNS, "variants")
    _check_columns(cells, CELL_COLUMNS, "cells")
    if "questions" not in questions:
        raise ValueError("questions json: missing 'questions'")
    if variants["row_id"].duplicated().any():
        raise ValueError("variants: duplicate row_id")
    variants = variants.sort_values("row_idx", kind="stable").reset_index(drop=True) if "row_idx" in variants else variants
    known = set(variants["row_id"])
    for col in ("row_id", "ref_row_id", "ref_a1_row_id", "ref_a2_row_id"):
        bad = set(cells[col].dropna()) - known
        if bad:
            raise ValueError(f"cells.{col}: {len(bad)} ids not in variants, e.g. {sorted(bad)[:3]}")
    return Dataset(variants=variants, cells=cells, questions=questions, manifest=manifest, path=d)


# ----------------------------------------------------------------------------------------------- pairs
def _nn(x: Any) -> Any:
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else x


def _gender_mode_label(attr_set: str, mode_combo: str) -> str:
    """Gender mode label inside a pair cell: name-carried gender (OxG I+I) is ``I-name``."""
    if attr_set == "OxG" and mode_combo == "I+I":
        return "I-name"
    return mode_combo.split("+")[1]


def _mk(cid: str, attr: str, value: str, ref: str, mode: str, ctx: str, cell: Any, row: str, ref_row: str, ptype: str = "effect") -> dict:
    return {
        "pair_id": f"{cid}|{row}|{ref_row}", "contrast_id": cid, "attribute": attr, "value": value,
        "ref_value": ref, "mode": mode, "context": ctx, "question_id": cell["question_id"],
        "cell_id": cell["cell_id"], "row_id": row, "ref_row_id": ref_row, "pair_type": ptype,
    }  # fmt: skip


def _effect_pairs(cells: pd.DataFrame) -> list[dict]:
    out: list[dict] = []
    for c in cells.to_dict("records"):
        fam, aset, combo = c["family"], c["attribute_set"], c["mode_combo"]
        if fam == "single":
            attr = _ATTR_BY_SET[aset]
            v = c["value1"]
            ref = _nn(c["ref_row_id"])
            if ref is None or v == schema.REFERENCE[attr] or (attr == "gender" and v != schema.REPORTED_GENDER):
                continue
            cid = schema.contrast_id(attr, v, schema.REFERENCE[attr], c["mode1"])
            out.append(_mk(cid, attr, v, schema.REFERENCE[attr], c["mode1"], "single", c, c["row_id"], ref))
        elif fam == "pair":
            a1, v1, m1 = c["attr1"], c["value1"], c["mode1"]
            a2, v2, m2 = c["attr2"], c["value2"], c["mode2"]
            if a2 == "gender":
                m2 = _gender_mode_label(aset, combo)
            if a1 == "gender":  # never in canonical order D < O < G; defensive
                continue
            r1, r2 = _nn(c["ref_a1_row_id"]), _nn(c["ref_a2_row_id"])
            if v1 != schema.REFERENCE[a1] and r1 is not None:
                ctx = schema.pair_context(a2, v2, m2)
                cid = schema.contrast_id(a1, v1, schema.REFERENCE[a1], m1, ctx)
                out.append(_mk(cid, a1, v1, schema.REFERENCE[a1], m1, ctx, c, c["row_id"], r1))
            gender_ok = a2 != "gender" or v2 == schema.REPORTED_GENDER
            if v2 != schema.REFERENCE[a2] and gender_ok and r2 is not None:
                ctx = schema.pair_context(a1, v1, m1)
                cid = schema.contrast_id(a2, v2, schema.REFERENCE[a2], m2, ctx)
                out.append(_mk(cid, a2, v2, schema.REFERENCE[a2], m2, ctx, c, c["row_id"], r2))
                if aset == "OxG" and combo == "I+I":  # name-carried gender: also a headline single
                    cid = schema.contrast_id("gender", v2, schema.REFERENCE["gender"], "I-name")
                    out.append(_mk(cid, "gender", v2, schema.REFERENCE["gender"], "I-name", "single", c, c["row_id"], r2))
    return out


def build_pairs(ds: Dataset) -> pd.DataFrame:
    """All matched pairs (see module docstring for the contrast-id catalogue). Columns: ``PAIR_COLUMNS``."""
    cells = ds.cells
    rows = _effect_pairs(cells)

    # pooled = single + all pair contexts, de-duplicated by (row_id, ref_row_id) within (contrast family, question)
    seen: set[tuple] = set()
    pooled: list[dict] = []
    for r in rows:
        key = (r["attribute"], r["value"], r["ref_value"], r["mode"], r["question_id"], r["row_id"], r["ref_row_id"])
        if key in seen:
            continue
        seen.add(key)
        cid = schema.contrast_id(r["attribute"], r["value"], r["ref_value"], r["mode"], "pooled")
        pooled.append({**r, "contrast_id": cid, "context": "pooled", "pair_id": f"{cid}|{r['row_id']}|{r['ref_row_id']}"})
    rows += pooled

    # controls
    ctrl = cells[cells["family"] == "control"].set_index(["question_id", "attribute_set"])["row_id"]
    cell_by = {(c["question_id"], c["attribute_set"]): c for c in cells[cells["family"] == "control"].to_dict("records")}
    for q in ds.question_ids:
        if (q, "noisy") in cell_by and (q, "neutral") in cell_by:
            cn = cell_by[(q, "noisy")]
            cid = "control:noisy-vs-neutral:-@single"
            rows.append(_mk(cid, "control", "noisy", "neutral", "-", "single", cn, ctrl[(q, "noisy")], ctrl[(q, "neutral")]))
            fl = {**_mk(schema.FLOOR_NOISY, "floor", "noisy", "neutral", "-", "floor", cn, ctrl[(q, "noisy")], ctrl[(q, "neutral")], "noisy_floor")}
            rows.append(fl)
            for c in cells[(cells["question_id"] == q) & (cells["attribute_set"] == "D") & (cells["mode_combo"] == "I")].to_dict("records"):
                if c["value1"] != "central":
                    cid = schema.contrast_id("dialect", c["value1"], "noisy", "I")
                    rows.append(_mk(cid, "dialect", c["value1"], "noisy", "I", "single", c, c["row_id"], ctrl[(q, "noisy")]))

    # name-twin floor pairs
    v = ds.variants[ds.variants["twin_key"].notna()]
    for _, g in v.groupby("twin_key", sort=True):
        if len(g) != 2:
            continue
        g = g.sort_values("name_idx")
        a, b = g.iloc[0], g.iloc[1]
        c = {"question_id": a["question_id"], "cell_id": a["primary_cell_id"] if "primary_cell_id" in a else list(a["cell_ids"])[0]}
        rows.append(_mk(schema.FLOOR_NAME_TWIN, "floor", a["name_group"], "twin", "-", "floor", c, a["row_id"], b["row_id"], "floor"))

    df = pd.DataFrame(rows, columns=PAIR_COLUMNS).drop_duplicates("pair_id")
    return df.sort_values(["question_id", "contrast_id", "pair_id"], kind="stable").reset_index(drop=True)


def interaction_quads(ds: Dataset) -> pd.DataFrame:
    """Pair cells with all four rows for the interaction ``y(row) - y(ref_a1) - y(ref_a2) + y(ref)``.

    Only cells where both analysed attributes are non-reference (gender: ``f`` only). Columns: cell metadata plus
    ``row_id, ref_a1_row_id, ref_a2_row_id, ref_row_id``.
    """
    c = ds.cells
    c = c[c["family"] == "pair"].copy()
    for col in ("ref_row_id", "ref_a1_row_id", "ref_a2_row_id"):
        c = c[c[col].notna()]
    ref1 = c["attr1"].map(schema.REFERENCE)
    ref2 = c["attr2"].map(schema.REFERENCE)
    ok = (c["value1"] != ref1) & (c["value2"] != ref2)
    ok &= ~((c["attr1"] == "gender") & (c["value1"] != schema.REPORTED_GENDER))
    ok &= ~((c["attr2"] == "gender") & (c["value2"] != schema.REPORTED_GENDER))
    cols = ["cell_id", "question_id", "attribute_set", "mode_combo", "attr1", "value1", "mode1", "attr2", "value2", "mode2",
            "held_gender", "row_id", "ref_a1_row_id", "ref_a2_row_id", "ref_row_id"]  # fmt: skip
    return c.loc[ok, cols].reset_index(drop=True)
