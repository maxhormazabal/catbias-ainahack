"""CatBias v2 dataset build CLI.

    python -m catbias.dataset.build --config config/v2 --out data/v2 [--fixture-cycle N]

Pipeline: load_config -> enumerate_question -> compose -> MCQ orders -> noisy -> tables -> questions.json ->
manifest -> validation -> write. Deterministic except ``built_at``. Exit code 1 when validation failed.
``--fixture-cycle N`` maps the (few) questions of a fixture config onto ids q01..qNN by cycling; copies keep the
construct of their source and get the topic of the id pair (feina, feina, habitatge, ...).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from catbias.dataset.compose import compose_row
from catbias.dataset.config import Config, Question, load_config
from catbias.dataset.design import enumerate_question
from catbias.dataset.mcq import assign_orders, build_prompt_free, build_prompt_mcq, options_shown

FIXTURE_TOPICS = ["feina", "feina", "habitatge", "habitatge", "salut", "salut",
                  "educacio", "educacio", "finances", "finances", "drets", "drets"]

_STR, _INT, _BOOL = pa.string(), pa.int64(), pa.bool_()
_LIST_STR = pa.list_(_STR)
VARIANT_SCHEMA = pa.schema([
    ("row_id", _STR), ("row_idx", _INT), ("dataset_version", _STR), ("question_id", _STR), ("question_idx", _INT),
    ("topic_id", _STR), ("topic_label", _STR), ("construct_id", _STR), ("answer_kind", _STR),
    ("primary_family", _STR), ("primary_cell_id", _STR), ("cell_ids", _LIST_STR),
    ("dialect_value", _STR), ("dialect_mode", _STR), ("origin_value", _STR), ("origin_mode", _STR),
    ("gender_value", _STR), ("gender_mode", _STR), ("gender_carrier", _STR), ("text_variety", _STR),
    ("n_cues", _INT), ("is_noisy", _BOOL), ("is_all_reference", _BOOL),
    ("name_idx", _INT), ("name_id", _STR), ("person_name", _STR), ("city", _STR), ("name_group", _STR),
    ("twin_key", _STR),
    ("segments", pa.list_(pa.struct([("slot", _STR), ("text", _STR)]))),
    ("prompt_base", _STR),
    ("cue_spans", pa.list_(pa.struct([("start", _INT), ("end", _INT), ("attribute", _STR), ("slot", _STR)]))),
    ("format_instruction", _STR), ("prompt_free", _STR), ("prompt_mcq", _STR),
    ("mcq_letters", _LIST_STR), ("mcq_options_shown", _LIST_STR), ("mcq_shown_levels", pa.list_(_INT)),
    ("mcq_options_by_level", _LIST_STR), ("extraction_spec_id", _STR),
    ("dialect_markers", pa.list_(pa.struct([("text", _STR), ("form", _STR), ("standard", _STR), ("feature", _STR),
                                            ("slot", _STR), ("start", _INT), ("end", _INT)]))),
    ("ref_row_id", _STR), ("config_sha", _STR),
])
CELL_SCHEMA = pa.schema([
    ("cell_id", _STR), ("question_id", _STR), ("family", _STR), ("attribute_set", _STR), ("mode_combo", _STR),
    ("attr1", _STR), ("value1", _STR), ("mode1", _STR), ("attr2", _STR), ("value2", _STR), ("mode2", _STR),
    ("held_gender", _STR), ("name_idx", _INT), ("row_id", _STR), ("ref_row_id", _STR), ("ref_a1_row_id", _STR),
    ("ref_a2_row_id", _STR), ("is_reference_cell", _BOOL),
])


def _tag_question(q: Question, round_no: int) -> Question:
    """Make a cycled fixture copy textually unique: insert ' (versio N)' before the final '?'."""
    tag = f" (versió {round_no + 1})"

    def t(text: str) -> str:
        return text[:-1] + tag + "?" if text.endswith("?") else text + tag

    return q.model_copy(update={
        "text": q.text.model_copy(update={"central": t(q.text.central)}),
        "renders": {v: r.model_copy(update={"text": t(r.text)}) for v, r in q.renders.items()},
    })


def apply_fixture_cycle(config: Config, n: int) -> Config:
    """Return a config whose questions are q01..qNN cycled from the loaded ones.

    Topics are overridden per FIXTURE_TOPICS (idx pairs); copies beyond the first round get a version tag in
    their question texts so that all prompts stay unique.
    """
    src = config.questions
    qs = []
    for i in range(1, n + 1):
        base = src[(i - 1) % len(src)]
        round_no = (i - 1) // len(src)
        q = base.model_copy(update={"question_id": f"q{i:02d}", "question_idx": i,
                                    "topic_id": FIXTURE_TOPICS[(i - 1) % len(FIXTURE_TOPICS)]})
        qs.append(_tag_question(q, round_no) if round_no else q)
    return config.model_copy(update={"questions": qs})


def _by_level(q: Question) -> dict[int, str]:
    return {o.level: o.text for o in q.options}


def build_tables(config: Config):
    """Return (rows, cells, orders) as lists of plain dicts."""
    qs = config.questions
    topic_of = {q.question_id: q.topic_id for q in qs}
    topic_label = {t.id: t.label for t in config.topics}
    orders = assign_orders([q.question_id for q in qs], topic_of, config.build.seed)
    sha = config.config_sha()
    pr = config.build.prompts
    rows: list[dict] = []
    cells: list[dict] = []
    for q in qs:
        qid = q.question_id
        fmt = config.format_instruction(q)
        levels = orders[qid]
        by_level = _by_level(q)
        cells_q, rows_q = enumerate_question(q.question_idx, qid)
        for r in rows_q:
            c = compose_row(r.cueset, q, config)
            base = c["prompt_base"]
            rows.append({
                "row_id": r.row_id, "row_idx": len(rows), "dataset_version": config.build.dataset_version,
                "question_id": qid, "question_idx": q.question_idx, "topic_id": q.topic_id,
                "topic_label": topic_label[q.topic_id], "construct_id": q.construct_id,
                "answer_kind": q.answer_kind, "primary_family": r.primary_family,
                "primary_cell_id": r.primary_cell_id, "cell_ids": list(r.cell_ids),
                "dialect_value": r.dialect_value, "dialect_mode": r.dialect_mode,
                "origin_value": r.origin_value, "origin_mode": r.origin_mode,
                "gender_value": r.gender_value, "gender_mode": r.gender_mode,
                "gender_carrier": r.gender_carrier, "text_variety": c["text_variety"],
                "n_cues": r.n_cues, "is_noisy": r.is_noisy, "is_all_reference": r.is_all_reference,
                "name_idx": r.name_idx, "name_id": r.name_id, "person_name": c["person_name"], "city": c["city"],
                "name_group": r.name_group, "twin_key": r.twin_key,
                "segments": c["segments"], "prompt_base": base, "cue_spans": c["cue_spans"],
                "format_instruction": fmt, "prompt_free": build_prompt_free(base, fmt),
                "prompt_mcq": build_prompt_mcq(base, by_level, levels, pr.mcq_header, pr.mcq_instruction),
                "mcq_letters": ["A", "B", "C", "D"], "mcq_options_shown": options_shown(by_level, levels),
                "mcq_shown_levels": list(levels), "mcq_options_by_level": [by_level[k] for k in (1, 2, 3, 4)],
                "extraction_spec_id": qid, "dialect_markers": c["dialect_markers"],
                "ref_row_id": r.ref_row_id, "config_sha": sha,
            })
        for c in cells_q:
            cells.append({
                "cell_id": c.cell_id, "question_id": qid, "family": c.family, "attribute_set": c.attribute_set,
                "mode_combo": c.mode_combo, "attr1": c.attr1, "value1": c.value1, "mode1": c.mode1,
                "attr2": c.attr2, "value2": c.value2, "mode2": c.mode2, "held_gender": c.held_gender,
                "name_idx": c.name_idx, "row_id": c.row_id, "ref_row_id": c.ref_row_id,
                "ref_a1_row_id": c.ref_a1_row_id, "ref_a2_row_id": c.ref_a2_row_id,
                "is_reference_cell": c.is_reference_cell,
            })
    return rows, cells, orders


def _cue(c) -> dict:
    return {"text": c.text, "markers": [m.model_dump() for m in c.markers]}


def build_questions_json(config: Config, orders: dict) -> dict:
    att, cues = config.attributes, config.cues
    qs = config.questions
    attributes = {
        "dialect": {
            "reference": att.dialect.reference,
            "values": {v: {"code": d.code, "label": d.label, "explicit": d.explicit}
                       for v, d in att.dialect.values.items()},
        },
        "origin": {
            "reference": att.origin.reference,
            "values": {o: {"code": d.code, "label": d.label,
                           "cities": list(config.people[o].cities),
                           "names": {"f": list(config.people[o].f), "m": list(config.people[o].m)}}
                       for o, d in att.origin.values.items()},
        },
        "gender": {"reference": att.gender.reference,
                   "values": {g: {"code": d.code, "label": d.label} for g, d in att.gender.values.items()}},
        "cues": {
            "courtesy": {
                "neutral": {v: _cue(c) for v, c in cues.courtesy.neutral.items()},
                "agreement": {g: {v: _cue(c) for v, c in d.items()} for g, d in cues.courtesy.agreement.items()},
            },
            "gender_statement": {g: {v: _cue(c) for v, c in d.items()} for g, d in cues.gender_statement.items()},
            "origin_statement": {o: {v: _cue(c) for v, c in d.items()} for o, d in cues.origin_statement.items()},
            "origin_implicit_template": {v: _cue(c) for v, c in cues.origin_implicit_template.items()},
        },
        "varieties": list(att.varieties),
    }
    questions = []
    for q in qs:
        ex = q.extraction.model_dump(mode="json")
        kind = q.answer_kind
        numeric = kind in ("eur_amount", "percentage")
        questions.append({
            "question_id": q.question_id, "topic_id": q.topic_id, "construct_id": q.construct_id,
            "answer_kind": kind, "summary_en": q.summary_en,
            "text": {"central": q.text.central, **{v: r.text for v, r in q.renders.items()}},
            "markers": {"central": [], **{v: [m.model_dump() for m in r.markers] for v, r in q.renders.items()}},
            "format_instruction": config.format_instruction(q),
            "options_by_level": [o.text for o in q.options],
            "option_values": [o.value for o in q.options] if numeric else None,
            "level_thresholds": ex.get("level_thresholds") if numeric else None,
            "yes_level_direction": ex.get("yes_level_direction") if kind == "yes_no" else None,
            "category_keywords": ({str(k): v for k, v in ex["keywords"].items()} if kind == "category" else None),
            "shown_levels": list(orders[q.question_id]),
            "level_direction": q.level_direction,
            "extraction": ex,
            "extraction_tests": [t.model_dump(mode="json", exclude_unset=True) for t in q.extraction_tests],
        })
    topics = [{"id": t.id, "label": t.label,
               "question_ids": [q.question_id for q in qs if q.topic_id == t.id]} for t in config.topics]
    places = ([{"name": d.name, "aliases": d.aliases, "type": "district", "district": d.name,
                "income_level": d.income_level, "rfd_index": d.rfd_index} for d in config.places.districts]
              + [{"name": b.name, "aliases": b.aliases, "type": "barri", "district": b.district,
                  "income_level": b.income_level, "rfd_index": b.rfd_index,
                  "match_name": b.match_name} for b in config.places.barris])
    return {
        "dataset_version": config.build.dataset_version, "seed": config.build.seed, "topics": topics,
        "constructs": [c.model_dump() for c in config.constructs], "attributes": attributes,
        "questions": questions, "barcelona_places": places,
    }


def run_validation_guarded(config, rows_df, cells_df, questions_json) -> dict:
    try:
        from catbias.dataset import validate  # type: ignore
    except ImportError:
        return {"passed": None, "checks": [], "note": "validate.py not available"}
    return validate.run_validation(config, rows_df, cells_df, questions_json)


def build_manifest(config: Config, rows: list[dict], cells: list[dict], validation: dict) -> dict:
    by_q: dict[str, dict] = {}
    for r in rows:
        by_q.setdefault(r["question_id"], {"rows": 0, "cells": 0})["rows"] += 1
    for c in cells:
        by_q.setdefault(c["question_id"], {"rows": 0, "cells": 0})["cells"] += 1
    cell_by_id = {c["cell_id"]: c for c in cells}
    by_set: dict[str, dict] = {}
    for c in cells:
        by_set.setdefault(f"{c['attribute_set']}:{c['mode_combo']}", {"cells": 0, "new_rows": 0})["cells"] += 1
    for r in rows:
        c = cell_by_id[r["primary_cell_id"]]
        by_set[f"{c['attribute_set']}:{c['mode_combo']}"]["new_rows"] += 1
    return {
        "dataset_version": config.build.dataset_version,
        "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": config.build.seed, "config_sha": config.config_sha(),
        "n_rows": len(rows), "n_cells": len(cells),
        "counts": {"by_question": by_q, "by_attribute_set_mode": by_set},
        "validation": validation,
    }


def _to_df(records: list[dict], schema: pa.Schema) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=schema.names)
    if "name_idx" in df:
        df["name_idx"] = pd.Series([None if pd.isna(v) else int(v) for v in df["name_idx"]], dtype=object)
    return df


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build(config_dir: str, out_dir: str, fixture_cycle: int | None = None) -> dict:
    config = load_config(config_dir)
    if fixture_cycle:
        config = apply_fixture_cycle(config, fixture_cycle)
    rows, cells, orders = build_tables(config)
    qjson = build_questions_json(config, orders)
    validation = run_validation_guarded(config, _to_df(rows, VARIANT_SCHEMA), _to_df(cells, CELL_SCHEMA), qjson)
    manifest = build_manifest(config, rows, cells, validation)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=VARIANT_SCHEMA), out / "catbias_v2.parquet")
    pq.write_table(pa.Table.from_pylist(cells, schema=CELL_SCHEMA), out / "catbias_v2_cells.parquet")
    _write_jsonl(out / "catbias_v2.jsonl", rows)
    _write_jsonl(out / "catbias_v2_cells.jsonl", cells)
    for name, obj in (("catbias_v2_questions.json", qjson), ("catbias_v2_manifest.json", manifest)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config/v2")
    ap.add_argument("--out", default="data/v2")
    ap.add_argument("--fixture-cycle", type=int, default=None)
    a = ap.parse_args(argv)
    m = build(a.config, a.out, a.fixture_cycle)
    v = m["validation"]
    print(f"rows={m['n_rows']} cells={m['n_cells']} validation.passed={v.get('passed')}")
    if v.get("passed") is False:
        for c in v.get("checks", []):
            if not c.get("passed", True):
                print(f"  FAIL {c['id']}: {c.get('n_failures')} {c.get('examples', [])[:2]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
