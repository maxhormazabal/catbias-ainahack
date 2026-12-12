"""Shared helpers for writing app JSON files (envelope, NaN-safe writer, results index)."""

from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path
from typing import Any

# Repo root = .../src/catbias_eval/export/common.py -> parents[3]
REPO_ROOT = Path(__file__).resolve().parents[3]
APP_DATA = REPO_ROOT / "app" / "public" / "data"
MAX_BYTES = 5 * 1024 * 1024
FLOAT_DECIMALS = 4

# Mirrors SCHEMAS in app/src/lib/data-types.ts.
SCHEMAS: dict[str, str] = {
    "questions": "catbias.questions/v2",
    "variants_index": "catbias.variants_index/v2",
    "variants": "catbias.variants/v2",
    "cells": "catbias.cells/v2",
    "pipeline": "catbias.pipeline/v2",
    "metrics": "catbias.metrics/v2",
    "results_index": "catbias.results_index/v2",
    "manifest": "catbias.manifest/v2",
    "effects": "catbias.effects/v2",
    "main_table": "catbias.main_table/v2",
    "transitions": "catbias.transitions/v2",
    "text_distance": "catbias.text_distance/v2",
    "text_shift": "catbias.text_shift/v2",
    "noise_floor": "catbias.noise_floor/v2",
    "convergence": "catbias.convergence/v2",
    "position": "catbias.position/v2",
    "intersections": "catbias.intersections/v2",
    "secondary": "catbias.secondary/v2",
    "regression": "catbias.regression/v2",
    "responses": "catbias.responses/v2",
    "ground_truth": "catbias.ground_truth/v2",
    "recovery": "catbias.recovery/v2",
    "acceptance": "catbias.acceptance/v2",
    # pipeline 2 (marked-persona benchmark)
    "marked_questions": "catbias.marked_questions/v1",
    "marked_prompts": "catbias.marked_prompts/v1",
    "marked_manifest": "catbias.marked_manifest/v1",
    "marked_effects": "catbias.marked_effects/v1",
    "marked_dimensions": "catbias.marked_dimensions/v1",
    "marked_templates": "catbias.marked_templates/v1",
    "marked_recovery": "catbias.marked_recovery/v1",
    "dataset_compare": "catbias.dataset_compare/v1",
}


def envelope(
    schema: str,
    data: Any,
    *,
    simulated: bool,
    generator: str,
    bundle_id: str | None = None,
    description: str | None = None,
) -> dict:
    meta: dict[str, Any] = {
        "schema": schema,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": generator,
        "simulated": bool(simulated),
    }
    if bundle_id is not None:
        meta["bundle_id"] = bundle_id
    if description is not None:
        meta["description"] = description
    return {"meta": meta, "data": data}


def clean(obj: Any) -> Any:
    """NaN/Inf -> None and floats rounded to 4 decimals, recursively (numpy scalars tolerated)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return clean(obj.tolist())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, FLOAT_DECIMALS)
    return obj


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    text = json.dumps(clean(obj), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    n = len(text.encode("utf-8"))
    assert n <= MAX_BYTES, f"{path} is {n} bytes (> 5 MB); split it"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def write_envelope(rel_path: str, schema: str, data: Any, **meta: Any) -> Path:
    """Write an enveloped file at `app/public/data/<rel_path>`; `meta` = envelope() kwargs."""
    return write_json(APP_DATA / rel_path, envelope(schema, data, **meta))


INDEX_REL = "results/index.json"


def read_index() -> dict:
    p = APP_DATA / INDEX_REL
    if not p.exists():
        return {"default": None, "bundles": []}
    return json.loads(p.read_text(encoding="utf-8"))["data"]


def write_index(bundle_entry: dict, default: str | None = None, **meta: Any) -> Path:
    """Upsert `bundle_entry` (by bundle_id) into results/index.json; optionally set the default."""
    idx = read_index()
    bundles = [b for b in idx.get("bundles", []) if b["bundle_id"] != bundle_entry["bundle_id"]]
    bundles.append(bundle_entry)
    idx["bundles"] = bundles
    idx["default"] = default or idx.get("default") or bundle_entry["bundle_id"]
    meta.setdefault("simulated", any(b.get("kind") == "sim" for b in bundles))
    meta.setdefault("generator", "src/catbias_eval/export/common.py")
    return write_envelope(INDEX_REL, SCHEMAS["results_index"], idx, **meta)
