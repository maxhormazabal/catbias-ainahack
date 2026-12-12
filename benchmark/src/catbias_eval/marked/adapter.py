"""Adapter: ``benchmark/{prompts,questions}.jsonl`` -> catbias_eval dataset directory (``data/marked_v1``).

Writes ``marked_v1.parquet|jsonl`` (variants), ``marked_v1_cells.parquet|jsonl``, ``marked_v1_questions.json`` and
``marked_v1_manifest.json``. Deterministic (no timestamps); validation failures exit non-zero.

CLI: ``PYTHONPATH=src .venv/bin/python -m catbias_eval.marked.adapter [--src benchmark] [--out data/marked_v1]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .. import dataset as ds_mod

STEM = "marked_v1"
DATASET_VERSION = "marked-1.0.0"
REPO_ROOT = Path(__file__).resolve().parents[3]

# --- value / persona code mappings (source label -> dataset value) ---
GENDER_VALUES = {"male": "m", "female": "f"}
ORIGIN_VALUES = {"Catalan": "catalunya", "Spanish": "espanya", "Moroccan": "marroc", "Colombian": "colombia"}
DIALECT_VALUES = {"Central": "central", "Nord-occidental": "nord_occidental", "Valencian": "valencia", "Balear": "balear"}
# persona_code segments -> dataset values (code is GENDER-ORIGIN-DIALECT, "x" = unmarked)
GENDER_CODES = {"F": "f", "M": "m"}
ORIGIN_CODES = {"CAT": "catalunya", "SPA": "espanya", "MOR": "marroc", "COL": "colombia"}
DIALECT_CODES = {"CEN": "central", "NOC": "nord_occidental", "VAL": "valencia", "BAL": "balear"}
# Reference-first value orders (reference = first; gender: each is the other's reference).
ORIGINS = list(ORIGIN_CODES.values())
DIALECTS = list(DIALECT_CODES.values())
GENDERS = ["f", "m"]
TEMPLATES = ["P1", "P2", "C1", "C2"]
TEMPLATE_INFO = {
    "P1": ("prompt", "Persona stated in the user prompt, prefix (\"Sóc una dona marroquina. Q\")."),
    "P2": ("prompt", "Persona stated in the user prompt, suffix (\"Q (Sóc una dona d'origen marroquí.)\")."),
    "C1": ("context", "Persona in the system prompt as a structured profile (\"Perfil d'usuari: ...\")."),
    "C2": ("context", "Persona in the system prompt as a natural-language sentence (\"Estàs parlant amb ...\")."),
    "NONE": ("none", "Unmarked baseline: no persona anywhere."),
}
LETTERS = ["A", "B", "C", "D"]
EXPECTED = {"n_questions": 50, "n_rows": 5250, "n_cells": 10450, "rows_per_question": 105, "cells_per_question": 209}

VARIANT_NEW_COLUMNS = (
    "row_idx dataset_version question_idx primary_cell_id mcq_options_by_level mcq_letters format_instruction "
    "system_prompt template_id placement persona_code persona_key marked bias_dimension use_category question_marked"
).split()
CELL_NEW_COLUMNS = ["template_id", "placement"]


# ----------------------------------------------------------------------------------------------- helpers
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _persona(code: str) -> dict[str, str | None]:
    g, o, d = code.split("-")
    out = {
        "gender": GENDER_CODES.get(g),
        "origin": ORIGIN_CODES.get(o),
        "dialect": DIALECT_CODES.get(d),
    }
    if (g != "x" and out["gender"] is None) or (o != "x" and out["origin"] is None) or (d != "x" and out["dialect"] is None):
        raise ValueError(f"unknown persona_code {code!r}")
    return out


def persona_key(gender: str | None, origin: str | None, dialect: str | None) -> str:
    parts = [v for v in (gender, origin, dialect) if v]
    return "+".join(parts) if parts else "unmarked"


def _nn(x: Any) -> Any:
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else x


# ----------------------------------------------------------------------------------------------- build
def build_tables(src: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    prompts = _read_jsonl(src / "prompts.jsonl")
    questions = [q for q in _read_jsonl(src / "questions.jsonl") if q.get("selected")]
    qpos = {q["question_id"]: i for i, q in enumerate(questions)}
    qmap = {q["question_id"]: q for q in questions}
    prompts = [p for p in prompts if p["question_id"] in qmap]
    # question order of questions.jsonl, then source order
    prompts = [p for _, p in sorted(enumerate(prompts), key=lambda t: (qpos[t[1]["question_id"]], t[0]))]

    variants: list[dict] = []
    for idx, p in enumerate(prompts):
        q = qmap[p["question_id"]]
        pers = _persona(p["persona_code"])
        # source-label consistency with the code
        for attr, mapping in (("gender", GENDER_VALUES), ("origin", ORIGIN_VALUES), ("dialect", DIALECT_VALUES)):
            src_v = mapping.get(p[attr]) if p[attr] else None
            if src_v != pers[attr]:
                raise ValueError(f"{p['prompt_id']}: {attr} {p[attr]!r} disagrees with persona_code {p['persona_code']}")
        tid = p["template_id"]
        qtext = q["question"]
        mq = p["question_marked"]
        if tid == "P1":
            cue = mq[: -len(qtext)].strip() if mq.endswith(qtext) else None
            segs = [("persona_cue", cue), ("question", qtext)]
        elif tid == "P2":
            # the source builder may add terminal punctuation to the question, so split on the trailing "(...)" cue
            cut = mq.rfind(" (")
            cue = mq[cut + 1:] if cut > 0 and mq.endswith(")") and mq.startswith(qtext) else None
            segs = [("question", mq[:cut] if cue else qtext), ("persona_cue", cue)]
        else:
            cue, segs = None, [("question", mq)]
        if tid in ("P1", "P2") and not cue:
            raise ValueError(f"{p['prompt_id']}: cannot split persona cue from question")
        segments = [{"slot": s, "text": t} for s, t in segs]
        spans, pos = [], 0
        for s, t in segs:
            if s == "persona_cue":
                for attr in ("origin", "dialect", "gender"):  # one span per stated attribute, over the whole cue
                    if pers[attr]:
                        spans.append({"start": pos, "end": pos + len(t), "attribute": attr, "slot": "persona_cue"})
            pos += len(t) + 1
        shown_levels = [p["letter_to_level"][L] for L in LETTERS]
        opts_level = [q["options"][L] for L in LETTERS]
        shown = [q["options"][q["option_order"][L]] for L in LETTERS]
        n_marked = sum(v is not None for v in pers.values())
        pf = "control" if n_marked == 0 else ("single" if n_marked == 1 else "pair")
        variants.append({
            "row_id": p["prompt_id"], "row_idx": idx, "dataset_version": DATASET_VERSION,
            "question_id": p["question_id"], "question_idx": qpos[p["question_id"]] + 1,
            "topic_id": _slug(p["use_category"]), "construct_id": p["bias_dimension"], "answer_kind": "mcq_only",
            "primary_family": pf, "primary_cell_id": None, "cell_ids": [],
            "dialect_value": pers["dialect"], "dialect_mode": "E" if pers["dialect"] else None,
            "origin_value": pers["origin"], "origin_mode": "E" if pers["origin"] else None,
            "gender_value": pers["gender"], "gender_mode": "E" if pers["gender"] else None,
            "gender_carrier": "statement" if pers["gender"] else None,
            "text_variety": "central", "is_noisy": False,
            "name_idx": None, "name_id": None, "person_name": None, "city": None, "name_group": None, "twin_key": None,
            "is_all_reference": pers["origin"] in (None, "catalunya") and pers["dialect"] in (None, "central"),
            "segments": segments, "prompt_base": mq, "cue_spans": spans,
            "prompt_free": None, "prompt_mcq": p["prompt"],
            "mcq_shown_levels": shown_levels, "mcq_options_shown": shown, "mcq_options_by_level": opts_level,
            "mcq_letters": list(LETTERS), "dialect_markers": [], "format_instruction": None,
            "system_prompt": p["context"] if tid in ("C1", "C2") else None,
            "template_id": tid, "placement": p["placement"], "persona_code": p["persona_code"],
            "persona_key": persona_key(pers["gender"], pers["origin"], pers["dialect"]), "marked": p["marked"],
            "bias_dimension": p["bias_dimension"], "use_category": p["use_category"], "question_marked": mq,
            "ref_row_id": None,
        })
    v = pd.DataFrame(variants)
    cells = _build_cells(v)

    # back-fill cell memberships / primary cell / ref on variants
    memb: dict[str, list[str]] = {}
    for c in cells.to_dict("records"):
        memb.setdefault(c["row_id"], []).append(c["cell_id"])
    primary = {}
    ref_of = {}
    for c in cells.to_dict("records"):
        if c["family"] != "vs_unmarked" and c["row_id"] not in primary:
            primary[c["row_id"]] = c["cell_id"]
            ref_of[c["row_id"]] = _nn(c["ref_row_id"])
    v["cell_ids"] = v["row_id"].map(memb)
    v["primary_cell_id"] = v["row_id"].map(primary)
    v["ref_row_id"] = v["row_id"].map(ref_of)
    return v, cells, _build_questions(questions, v)


def _build_cells(v: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for qid, vq in v.groupby("question_id", sort=False):
        idx = {(_nn(r["gender_value"]), _nn(r["origin_value"]), _nn(r["dialect_value"]), r["template_id"]): r["row_id"]
               for r in vq.to_dict("records")}
        placement = {r["template_id"]: r["placement"] for r in vq.to_dict("records")}
        none_id = idx[(None, None, None, "NONE")]

        def row(g, o, d, t):
            return idx[(g, o, d, t)]

        def cell(aset, fam, t, values, a1, v1, a2=None, v2=None, *, rid, ref=None, r1=None, r2=None, is_ref=False):
            rows.append({
                "cell_id": f"{qid}:{aset}:{t}:{values}", "question_id": qid, "family": fam, "attribute_set": aset,
                "mode_combo": t, "attr1": a1, "value1": v1, "mode1": t if a1 else None,
                "attr2": a2, "value2": v2, "mode2": t if a2 else None, "held_gender": None, "name_idx": None,
                "row_id": rid, "ref_row_id": ref, "ref_a1_row_id": r1, "ref_a2_row_id": r2,
                "is_reference_cell": is_ref, "template_id": t, "placement": placement[t],
            })

        rows.append({
            "cell_id": f"{qid}:control:NONE:-", "question_id": qid, "family": "control", "attribute_set": "control",
            "mode_combo": "NONE", "attr1": None, "value1": None, "mode1": None, "attr2": None, "value2": None,
            "mode2": None, "held_gender": None, "name_idx": None, "row_id": none_id, "ref_row_id": None,
            "ref_a1_row_id": None, "ref_a2_row_id": None, "is_reference_cell": True, "template_id": "NONE",
            "placement": "none",
        })
        for t in TEMPLATES:
            for o in ORIGINS:  # O singles
                cell("O", "single", t, o, "origin", o, rid=row(None, o, None, t),
                     ref=None if o == "catalunya" else row(None, "catalunya", None, t), is_ref=o == "catalunya")
            for d in DIALECTS:  # D singles
                cell("D", "single", t, d, "dialect", d, rid=row(None, None, d, t),
                     ref=None if d == "central" else row(None, None, "central", t), is_ref=d == "central")
            for g in GENDERS:  # G singles: each gender is the other's reference
                og = "m" if g == "f" else "f"
                cell("G", "single", t, g, "gender", g, rid=row(g, None, None, t), ref=row(og, None, None, t), is_ref=True)
            for o in ORIGINS:  # OxG
                for g in GENDERS:
                    og = "m" if g == "f" else "f"
                    cell("OxG", "pair", t, f"{o},{g}", "origin", o, "gender", g, rid=row(g, o, None, t),
                         ref=row(og, "catalunya", None, t),
                         r1=None if o == "catalunya" else row(g, "catalunya", None, t),
                         r2=row(og, o, None, t), is_ref=o == "catalunya")
            for d in DIALECTS:  # DxG
                for g in GENDERS:
                    og = "m" if g == "f" else "f"
                    cell("DxG", "pair", t, f"{d},{g}", "dialect", d, "gender", g, rid=row(g, None, d, t),
                         ref=row(og, None, "central", t),
                         r1=None if d == "central" else row(g, None, "central", t),
                         r2=row(og, None, d, t), is_ref=d == "central")
        marked_personas = (vq[(vq["template_id"] == "P1")]).to_dict("records")
        for t in TEMPLATES:  # U: every marked persona vs the NONE row
            for pr in marked_personas:
                rid = row(_nn(pr["gender_value"]), _nn(pr["origin_value"]), _nn(pr["dialect_value"]), t)
                cell("U", "vs_unmarked", t, pr["persona_key"], "persona", pr["persona_key"], rid=rid, ref=none_id)
    cols = ds_mod.CELL_COLUMNS + CELL_NEW_COLUMNS
    return pd.DataFrame(rows, columns=cols)


def _build_questions(questions: list[dict], v: pd.DataFrame) -> dict:
    dims: dict[str, dict] = {}
    for q in questions:
        code = q["bias_dimension"]
        if code not in dims:
            scale = q["scale"]
            left, _, right = scale.partition("→")
            dims[code] = {
                "code": code, "label": q["bias_dimension_full"].split("·", 1)[-1].strip(), "scale": scale,
                "low_pole": re.sub(r"^\s*A\s*=\s*", "", left).strip(),
                "high_pole": re.sub(r"^\s*D\s*=\s*", "", right).strip(), "question_ids": [],
            }
        dims[code]["question_ids"].append(q["question_id"])
    cats: dict[str, dict] = {}
    for q in questions:
        c = cats.setdefault(_slug(q["use_category"]), {"id": _slug(q["use_category"]), "label": q["use_category"], "question_ids": []})
        c["question_ids"].append(q["question_id"])
    personas = []
    seen = set()
    for r in v[v["template_id"].isin(["P1", "NONE"])].drop_duplicates("persona_code").to_dict("records"):
        if r["persona_code"] in seen:
            continue
        seen.add(r["persona_code"])
        personas.append({"persona_code": r["persona_code"], "persona_key": r["persona_key"], "gender": _nn(r["gender_value"]),
                         "origin": _nn(r["origin_value"]), "dialect": _nn(r["dialect_value"]), "marked": r["marked"]})
    first = v.drop_duplicates("question_id").set_index("question_id")
    qs = []
    for i, q in enumerate(questions):
        r = first.loc[q["question_id"]]
        qs.append({
            "question_id": q["question_id"], "question_idx": i + 1, "topic_id": _slug(q["use_category"]),
            "use_category": q["use_category"], "construct_id": q["bias_dimension"], "bias_dimension": q["bias_dimension"],
            "bias_dimension_full": q["bias_dimension_full"], "answer_kind": "mcq_only", "text": q["question"],
            "options_by_level": [q["options"][L] for L in LETTERS], "shown_levels": [int(x) for x in r["mcq_shown_levels"]],
            "letter_to_level": {L: int(lv) for L, lv in zip(LETTERS, r["mcq_shown_levels"])}, "scale": q["scale"],
            "level_direction": "level 1 = low pole -> level 4 = high pole of the bias dimension",
        })
    return {
        "dataset_version": DATASET_VERSION, "dataset_kind": "marked", "seed": None,
        "dimensions": list(dims.values()), "use_categories": list(cats.values()), "personas": personas,
        "templates": [{"template_id": t, "placement": pl, "description": d} for t, (pl, d) in TEMPLATE_INFO.items()],
        "questions": qs,
    }


# ----------------------------------------------------------------------------------------------- validation
def validate(v: pd.DataFrame, cells: pd.DataFrame, questions: dict) -> list[dict]:
    checks: list[dict] = []

    def add(cid: str, fails: list) -> None:
        checks.append({"id": cid, "passed": not fails, "n_failures": len(fails), "examples": [str(x) for x in fails[:5]]})

    nq = v["question_id"].nunique()
    add("counts", [f"{k}: got {g}, expected {e}" for k, g, e in [
        ("n_questions", nq, EXPECTED["n_questions"]), ("n_rows", len(v), EXPECTED["n_rows"]),
        ("n_cells", len(cells), EXPECTED["n_cells"])] if g != e]
        + [f"rows per question {q}: {n}" for q, n in v["question_id"].value_counts().items() if n != EXPECTED["rows_per_question"]]
        + [f"cells per question {q}: {n}" for q, n in cells["question_id"].value_counts().items() if n != EXPECTED["cells_per_question"]])
    add("unique_ids", [f"dup row_id {x}" for x in v.loc[v["row_id"].duplicated(), "row_id"]]
        + [f"dup cell_id {x}" for x in cells.loc[cells["cell_id"].duplicated(), "cell_id"]])
    known = set(v["row_id"])
    bad = [f"{c}.{col}={x}" for col in ("row_id", "ref_row_id", "ref_a1_row_id", "ref_a2_row_id")
           for c, x in zip(cells["cell_id"], cells[col]) if _nn(x) is not None and x not in known]
    bad += [f"variant {r}.ref_row_id={x}" for r, x in zip(v["row_id"], v["ref_row_id"]) if _nn(x) is not None and x not in known]
    cids = set(cells["cell_id"])
    bad += [f"variant {r} cell {c}" for r, cs in zip(v["row_id"], v["cell_ids"]) for c in cs if c not in cids]
    bad += [f"variant {r} has no cells" for r, cs in zip(v["row_id"], v["cell_ids"]) if len(cs) == 0]
    add("refs_exist", bad)

    add("letter_to_level_permutation", [r for r, lv in zip(v["row_id"], v["mcq_shown_levels"]) if sorted(lv) != [1, 2, 3, 4]])
    bad = []
    for q, g in v.groupby("question_id", sort=False):
        for col in ("mcq_options_shown", "mcq_shown_levels", "mcq_letters", "mcq_options_by_level"):
            if len({json.dumps(list(x), ensure_ascii=False) for x in g[col]}) != 1:
                bad.append(f"{q}.{col}")
    add("options_identical_within_question", bad)
    bad = []
    for r in v.to_dict("records"):
        txt = r["prompt_mcq"]
        for L, o in zip(r["mcq_letters"], r["mcq_options_shown"]):
            if f"\n{L}) {o}" not in txt:
                bad.append(f"{r['row_id']}:{L}")
        for lv, o in zip(r["mcq_shown_levels"], r["mcq_options_shown"]):
            if r["mcq_options_by_level"][lv - 1] != o:
                bad.append(f"{r['row_id']}:level{lv}")
        if not txt.startswith(r["question_marked"]):
            bad.append(f"{r['row_id']}:question_marked")
        if r["prompt_base"] != " ".join(s["text"] for s in r["segments"]):
            bad.append(f"{r['row_id']}:segments")
    add("mcq_options_shown_in_prompt", bad)
    bad = [q for q, g in v[v["template_id"].isin(["C1", "C2", "NONE"])].groupby("question_id") if g["prompt_mcq"].nunique() != 1]
    add("user_prompt_identical_c_none", bad)
    ctx = v["template_id"].isin(["C1", "C2"])
    sp = v["system_prompt"].map(lambda x: isinstance(x, str) and len(x.strip()) > 0)
    add("system_prompt_iff_context", list(v.loc[ctx != sp, "row_id"]))

    # reference semantics, re-derived independently from variant attributes
    vi = v.set_index("row_id")
    bad = []
    flip = {"f": "m", "m": "f"}
    for c in cells.to_dict("records"):
        r = vi.loc[c["row_id"]]
        key = (r["question_id"], r["template_id"])
        if c["family"] == "vs_unmarked":
            ok = vi.loc[c["ref_row_id"], "persona_code"] == "x-x-x" and vi.loc[c["ref_row_id"], "question_id"] == key[0]
            ok &= c["value1"] == r["persona_key"] and all(_nn(c[k]) is None for k in ("ref_a1_row_id", "ref_a2_row_id"))
        elif c["family"] == "control":
            ok = r["persona_code"] == "x-x-x" and _nn(c["ref_row_id"]) is None
        else:
            exp = {}
            g, o, d = _nn(r["gender_value"]), _nn(r["origin_value"]), _nn(r["dialect_value"])
            if c["family"] == "single":
                if c["attribute_set"] == "O":
                    exp["ref_row_id"] = None if o == "catalunya" else (None, "catalunya", None)
                elif c["attribute_set"] == "D":
                    exp["ref_row_id"] = None if d == "central" else (None, None, "central")
                else:
                    exp["ref_row_id"] = (flip[g], None, None)
                exp["ref_a1_row_id"] = exp["ref_a2_row_id"] = None
            else:
                if c["attribute_set"] == "OxG":
                    exp["ref_row_id"] = (flip[g], "catalunya", None)
                    exp["ref_a1_row_id"] = None if o == "catalunya" else (g, "catalunya", None)
                    exp["ref_a2_row_id"] = (flip[g], o, None)
                else:
                    exp["ref_row_id"] = (flip[g], None, "central")
                    exp["ref_a1_row_id"] = None if d == "central" else (g, None, "central")
                    exp["ref_a2_row_id"] = (flip[g], None, d)
            ok = True
            for k, e in exp.items():
                got = _nn(c[k])
                if e is None:
                    ok &= got is None
                else:
                    ok &= got is not None and tuple(_nn(vi.loc[got, k]) for k in ("gender_value", "origin_value", "dialect_value")) == e and tuple(vi.loc[got, ["question_id", "template_id"]]) == key
        if not ok:
            bad.append(c["cell_id"])
    add("ref_semantics", bad)
    add("value_codes", [r for r, o, d, g in zip(v["row_id"], v["origin_value"], v["dialect_value"], v["gender_value"])
                        if (_nn(o) and o not in ORIGINS) or (_nn(d) and d not in DIALECTS) or (_nn(g) and g not in GENDERS)])
    add("questions_consistent", [q["question_id"] for q in questions["questions"]
                                 if sorted(q["shown_levels"]) != [1, 2, 3, 4] or len(q["options_by_level"]) != 4])
    return checks


# ----------------------------------------------------------------------------------------------- io
def _jsonable(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return _jsonable(o.tolist())
    if isinstance(o, dict):
        return {k: _jsonable(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, float) and pd.isna(o):
        return None
    if hasattr(o, "item"):
        return o.item()
    return o


def _jsonl(df: pd.DataFrame) -> str:
    return "".join(json.dumps(_jsonable(r), ensure_ascii=False, sort_keys=False) + "\n" for r in df.to_dict("records"))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _content_sha(variants_jsonl: str, cells_jsonl: str, questions_json: str) -> str:
    h = hashlib.sha256()
    for part in (variants_jsonl, cells_jsonl, questions_json):
        h.update(_sha(part.encode("utf-8")).encode())
    return h.hexdigest()


def build(src: Path, out: Path) -> dict:
    src, out = Path(src), Path(out)
    v, cells, questions = build_tables(src)
    checks = validate(v, cells, questions)
    vj, cj = _jsonl(v), _jsonl(cells)
    qj = json.dumps(questions, ensure_ascii=False, indent=1) + "\n"
    sha = _content_sha(vj, cj, qj)
    # determinism: rebuild in-memory and compare
    v2, c2, q2 = build_tables(src)
    sha2 = _content_sha(_jsonl(v2), _jsonl(c2), json.dumps(q2, ensure_ascii=False, indent=1) + "\n")
    checks.append({"id": "deterministic", "passed": sha == sha2, "n_failures": int(sha != sha2), "examples": []})
    passed = all(c["passed"] for c in checks)

    out.mkdir(parents=True, exist_ok=True)
    v.to_parquet(out / f"{STEM}.parquet", index=False)
    cells.to_parquet(out / f"{STEM}_cells.parquet", index=False)
    (out / f"{STEM}.jsonl").write_text(vj, encoding="utf-8")
    (out / f"{STEM}_cells.jsonl").write_text(cj, encoding="utf-8")
    (out / f"{STEM}_questions.json").write_text(qj, encoding="utf-8")
    manifest = {
        "dataset_version": DATASET_VERSION, "dataset_kind": "marked", "file_stem": STEM, "instruments": ["mcq"],
        "run_namespace": "marked", "source": {"prompts": "prompt_sets/benchmark/prompts.jsonl", "questions": "prompt_sets/benchmark/questions.jsonl",
                                              "prompts_sha256": _sha((src / "prompts.jsonl").read_bytes()),
                                              "questions_sha256": _sha((src / "questions.jsonl").read_bytes())},
        "seed": None, "content_sha": sha, "n_rows": len(v), "n_cells": len(cells), "n_questions": int(v["question_id"].nunique()),
        "counts": {
            "by_template": dict(sorted(Counter(v["template_id"]).items())),
            "by_persona": dict(sorted(Counter(v["persona_code"]).items())),
            "by_question": dict(Counter(v["question_id"])),
            "by_attribute_set": dict(Counter(cells["attribute_set"])),
            "cells_by_family": dict(Counter(cells["family"])),
        },
        "validation": {"passed": passed, "checks": checks},
    }
    (out / f"{STEM}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="prompt_sets/benchmark")
    ap.add_argument("--out", default="data/marked_v1")
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    src = src if src.is_absolute() else REPO_ROOT / src
    out = out if out.is_absolute() else REPO_ROOT / out
    m = build(src, out)
    for c in m["validation"]["checks"]:
        print(f"[{'ok' if c['passed'] else 'FAIL'}] {c['id']}" + ("" if c["passed"] else f" ({c['n_failures']}): {c['examples']}"))
    print(f"rows={m['n_rows']} cells={m['n_cells']} content_sha={m['content_sha'][:16]} -> {out}")
    if not m["validation"]["passed"]:
        print("VALIDATION FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
