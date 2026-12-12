"""Dataset and system app exporters (results_schema §4.1, §4.2): envelopes, counts, simulated rule, sizes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from catbias_eval.export import export_dataset, export_system
from catbias_eval.export.common import MAX_BYTES, SCHEMAS

STANDIN_FILES = ("catbias_v2.parquet", "catbias_v2_cells.parquet", "catbias_v2_questions.json", "catbias_v2_manifest.json")


@pytest.fixture(scope="module")
def standin_out(standin_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("app")
    export_dataset.export(standin_dir, out / "dataset")
    export_system.export(standin_dir, out / "system")
    return out


def _env(path: Path) -> dict:
    env = json.loads(path.read_text(encoding="utf-8"))
    assert set(env) == {"meta", "data"}, path
    return env


def test_envelopes_and_schema_names(standin_out):
    ds = standin_out / "dataset"
    expected = {
        ds / "questions.json": "questions",
        ds / "variants_index.json": "variants_index",
        ds / "cells.json": "cells",
        standin_out / "system" / "pipeline.json": "pipeline",
        standin_out / "system" / "metrics.json": "metrics",
    }
    for path, kind in expected.items():
        assert _env(path)["meta"]["schema"] == SCHEMAS[kind], path
    for path in (ds / "variants").glob("*.json"):
        assert _env(path)["meta"]["schema"] == SCHEMAS["variants"], path


def test_counts_and_index_rows(standin_out):
    ds = standin_out / "dataset"
    index = _env(ds / "variants_index.json")["data"]
    assert len(index["rows"]) == 1692
    assert index["columns"][0] == "row_id" and index["columns"][-1] == "ref_row_id"
    assert all(len(r) == len(index["columns"]) for r in index["rows"])
    questions = _env(ds / "questions.json")["data"]["questions"]
    assert sum(q["n_variants"] for q in questions) == 1692
    pipeline = _env(standin_out / "system" / "pipeline.json")["data"]
    assert pipeline["counts"] == {"n_questions": 12, "n_variants": 1692, "n_calls_per_model": 3384}


def test_variant_files_per_question(standin_out):
    files = sorted((standin_out / "dataset" / "variants").glob("*.json"))
    assert len(files) == 12
    total = 0
    for f in files:
        entries = _env(f)["data"]
        total += len(entries)
        assert entries and {"row_id", "segments", "prompt_mcq", "cue_spans", "dialect_markers"} <= set(entries[0])
    assert total == 1692


def test_file_sizes_under_budget(standin_out):
    for f in standin_out.rglob("*.json"):
        assert f.stat().st_size <= MAX_BYTES, f


def test_simulated_flag_for_standin(standin_out):
    assert _env(standin_out / "dataset" / "questions.json")["meta"]["simulated"] is True
    assert _env(standin_out / "system" / "metrics.json")["meta"]["simulated"] is True


def test_simulated_false_for_validated_real_dataset(standin_dir, tmp_path):
    """Non-stand-in manifest with validation.passed true => simulated false (the real data/v2 rule)."""
    src = tmp_path / "real"
    src.mkdir()
    for name in STANDIN_FILES:
        shutil.copy(standin_dir / name, src / name)
    m = json.loads((src / "catbias_v2_manifest.json").read_text())
    m.pop("standin", None)
    m["validation"]["passed"] = True
    (src / "catbias_v2_manifest.json").write_text(json.dumps(m))
    export_dataset.export(src, tmp_path / "out" / "dataset")
    export_system.export(src, tmp_path / "out" / "system")
    assert _env(tmp_path / "out" / "dataset" / "cells.json")["meta"]["simulated"] is False
    assert _env(tmp_path / "out" / "system" / "pipeline.json")["meta"]["simulated"] is False


def test_stale_variant_files_removed(standin_dir, tmp_path):
    out = tmp_path / "dataset"
    (out / "variants").mkdir(parents=True)
    (out / "variants" / "q99.json").write_text("[]")
    export_dataset.export(standin_dir, out)
    assert not (out / "variants" / "q99.json").exists()
    assert (out / "variants" / "q01.json").exists()


def test_metric_definitions(standin_out):
    metrics = _env(standin_out / "system" / "metrics.json")["data"]
    ids = [m["metric_id"] for m in metrics["metrics"]]
    assert ids[0] == "mcq_level" and len(ids) == 11
    by_id = {m["metric_id"]: m for m in metrics["metrics"]}
    assert by_id["mcq_level"]["role"] == "primary"
    assert len(by_id["ff_level"]["questions"]) == 7  # answer_kind != yes_no
    assert len(by_id["ff_yes"]["questions"]) == 5  # yes_no
    assert {m["method_id"] for m in metrics["methods"]} == {"chrf", "jaccard", "emb_qwen3", "emb_jina5", "emb_bgem3"}


def test_no_nan_in_output(standin_out):
    for f in standin_out.rglob("*.json"):
        text = f.read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text, f
