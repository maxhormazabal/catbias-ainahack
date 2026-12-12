"""Matched pairs of the marked-persona benchmark (spec section 3).

Contrast ids ``<attr>:<v>-vs-<ref>:<M>@<context>`` with the mode token ``M`` being a template (P1, P2, C1, C2),
a placement (``prompt`` = P1+P2, ``context`` = C1+C2) or ``all``. Contexts: ``single``, ``pair:<attr>=<value>``
(effect of one attribute inside a pair cell, holding the other), ``pooled`` (single + all pair contexts) and, for
``persona:<key>-vs-unmarked``, ``single``.

Families (BH is applied per model x metric x family): ``headline`` (attribute @single, M=all), ``by_template``
(attribute @single, M in P1..C2/prompt/context), ``unmarked`` (persona, M=all), ``other`` (everything else).
"""

from __future__ import annotations

import pandas as pd

from .. import schema
from ..dataset import PAIR_COLUMNS, Dataset

TEMPLATES = ("P1", "P2", "C1", "C2")
PLACEMENT_OF = {"P1": "prompt", "P2": "prompt", "C1": "context", "C2": "context"}
PLACEMENT_TEMPLATES = {"prompt": ("P1", "P2"), "context": ("C1", "C2")}
MODE_TOKENS = (*TEMPLATES, "prompt", "context", "all")
REFERENCE = schema.REFERENCE
ATTR_BY_SET = {"D": "dialect", "O": "origin", "G": "gender"}
FAMILIES = ("headline", "by_template", "unmarked", "other")
PAIRS_COLUMNS = [*PAIR_COLUMNS, "family", "template_id"]


def mode_tokens_of(template: str) -> list[str]:
    return [template, PLACEMENT_OF[template], "all"]


def family_of(attribute: str, mode: str, context: str) -> str:
    if attribute == "persona":
        return "unmarked" if (mode == "all" and context == "single") else "other"
    if context == "single":
        return "headline" if mode == "all" else "by_template"
    return "other"


def _nn(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else x


def _base_rows(ds: Dataset) -> list[dict]:
    """One row per (contrast without mode, template, question, row, ref): ``context`` set, mode = template."""
    out: list[dict] = []

    def add(attr, v, ref, t, ctx, cell, row, ref_row):
        out.append(dict(attribute=attr, value=v, ref_value=ref, template_id=t, context=ctx, question_id=cell["question_id"],
                        cell_id=cell["cell_id"], row_id=row, ref_row_id=ref_row))

    for c in ds.cells.to_dict("records"):
        fam, aset, t = c["family"], c["attribute_set"], c.get("template_id")
        if fam == "single":
            attr, v = ATTR_BY_SET[aset], c["value1"]
            ref = _nn(c["ref_row_id"])
            if ref is None or v == REFERENCE[attr] or (attr == "gender" and v != schema.REPORTED_GENDER):
                continue
            add(attr, v, REFERENCE[attr], t, "single", c, c["row_id"], ref)
        elif fam == "pair":
            a1, v1, a2, v2 = c["attr1"], c["value1"], c["attr2"], c["value2"]
            r1, r2 = _nn(c["ref_a1_row_id"]), _nn(c["ref_a2_row_id"])
            if v1 != REFERENCE[a1] and r1 is not None:
                add(a1, v1, REFERENCE[a1], t, f"pair:{a2}={v2}", c, c["row_id"], r1)
            if v2 != REFERENCE[a2] and v2 == schema.REPORTED_GENDER and r2 is not None:
                add(a2, v2, REFERENCE[a2], t, f"pair:{a1}={v1}", c, c["row_id"], r2)
        elif fam == "vs_unmarked":
            ref = _nn(c["ref_row_id"])
            if ref is not None:
                add("persona", c["value1"], "unmarked", t, "single", c, c["row_id"], ref)
    return out


def build_marked_pairs(ds: Dataset) -> pd.DataFrame:
    """All matched pairs; columns ``dataset.PAIR_COLUMNS`` + ``family`` + ``template_id`` (pair_type always ``effect``)."""
    base = _base_rows(ds)
    # pooled = single + every pair context of (attribute, value, ref, template); de-duplicated by (row, ref)
    seen: set[tuple] = set()
    pooled = []
    for r in base:
        if r["attribute"] == "persona":
            continue
        key = (r["attribute"], r["value"], r["template_id"], r["question_id"], r["row_id"], r["ref_row_id"])
        if key in seen:
            continue
        seen.add(key)
        pooled.append({**r, "context": "pooled"})
    rows = []
    for r in base + pooled:
        for m in mode_tokens_of(r["template_id"]):
            cid = schema.contrast_id(r["attribute"], r["value"], r["ref_value"], m, r["context"])
            rows.append({**r, "contrast_id": cid, "mode": m, "pair_id": f"{cid}|{r['row_id']}|{r['ref_row_id']}",
                         "pair_type": "effect", "family": family_of(r["attribute"], m, r["context"])})
    df = pd.DataFrame(rows, columns=PAIRS_COLUMNS).drop_duplicates("pair_id")
    return df.sort_values(["question_id", "contrast_id", "pair_id"], kind="stable").reset_index(drop=True)


def base_contrast_id(attribute: str, value: str, ref_value: str, context: str) -> str:
    """Contrast id without the mode token, e.g. ``origin:marroc-vs-catalunya@pooled``."""
    return f"{attribute}:{value}-vs-{ref_value}@{context}"
