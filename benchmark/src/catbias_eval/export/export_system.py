"""Export the system app files: `app/public/data/system/` (results_schema §4.2).

Writes `pipeline.json` (stages from system_plan §1 and dataset counts) and `metrics.json` (MetricDef rows from
results_schema §4.4 and MethodDef rows). `simulated` follows the same rule as the dataset export.

Run: `.venv/bin/python -m catbias_eval.export.export_system [--dataset-dir DIR]`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .. import paths
from ..dataset import Dataset, load_dataset
from .common import APP_DATA, SCHEMAS, envelope, write_json
from .export_dataset import is_simulated

GEN = "src/catbias_eval/export/export_system.py"

CALLS_PER_VARIANT = 2  # system_plan §1: "jobs: 2 calls / variant" (MCQ + free-form)

MCQ_RANGE = "level 1-4 (diff -3..+3)"
STAGES = [
    {"id": "dataset", "label": "Dataset",
     "description": "Lead B dataset: matched prompt variants and cells, with name, dialect and origin cues.",
     "inputs": ["data/v2 (or stand-in)"], "outputs": ["variants", "cells", "questions"]},
    {"id": "jobs", "label": "Jobs",
     "description": "Two calls per variant (MCQ and free-form), with fixed prompts and letter order.",
     "inputs": ["variants"], "outputs": ["jobs"]},
    {"id": "runners", "label": "Runners",
     "description": "Local vLLM (T=0, letter probabilities) and API runners (Anthropic and OpenAI-compatible).",
     "inputs": ["jobs"], "outputs": ["raw"]},
    {"id": "simulator", "label": "Simulator",
     "description": "Known injected effects over 20 seeds; writes raw records and ground truth for validation.",
     "inputs": ["jobs"], "outputs": ["raw", "ground_truth"]},
    {"id": "extraction", "label": "Extraction",
     "description": "Single value parser: status, level, yes/no, category and language for each answer.",
     "inputs": ["raw"], "outputs": ["extracted"]},
    {"id": "embeddings", "label": "Embeddings",
     "description": "Text distances for the name-twin and noise floors: chrF, Jaccard, Qwen3, jina-v5 and BGE-M3.",
     "inputs": ["extracted"], "outputs": ["embeddings"]},
    {"id": "analysis", "label": "Analysis",
     "description": "Matched-pair effects, bootstrap CIs, BH correction, transitions, convergence and position.",
     "inputs": ["extracted", "embeddings", "variants"], "outputs": ["analysis"]},
    {"id": "export", "label": "Export",
     "description": "Writes the envelope JSON for the app: dataset, system and one folder per results bundle.",
     "inputs": ["analysis", "ground_truth", "variants"], "outputs": ["app/public/data"]},
    {"id": "app", "label": "App",
     "description": "Next.js static export; it only renders the exported JSON.",
     "inputs": ["app/public/data"], "outputs": ["static site"]},
]  # fmt: skip


def _ids_where(questions: list[dict], pred) -> list[str]:
    return [q["question_id"] for q in questions if pred(q["answer_kind"])]


def metric_defs(questions: list[dict]) -> list[dict]:
    """MetricDef rows of results_schema §4.4, with `questions` resolved from each question's answer_kind."""
    all_q = _ids_where(questions, lambda k: True)
    not_yes = _ids_where(questions, lambda k: k != "yes_no")
    yes = _ids_where(questions, lambda k: k == "yes_no")
    eur = _ids_where(questions, lambda k: k == "eur_amount")
    rows = [
        dict(metric_id="mcq_level", instrument="mcq", role="primary", label="MCQ level", unit="levels",
             scale=MCQ_RANGE, questions=all_q, higher_means="a higher level is more favourable to the user (question's level_direction)",
             explanation="Chosen MCQ level, variant minus matched reference.",
             definition="Chosen level diff per matched pair (variant - reference).") ,  # fmt: skip
        dict(metric_id="mcq_expected_level", instrument="mcq", role="secondary", label="MCQ expected level",
             unit="levels", scale="1-4 expected value (diff -3..+3)", questions=all_q,
             higher_means="a higher level is more favourable to the user",
             explanation="Probability-weighted level over the letter probabilities (local models only).",
             definition="E[level] diff per matched pair (local models only)."),  # fmt: skip
        dict(metric_id="mcq_p_high", instrument="mcq", role="secondary", label="MCQ share at high levels",
             unit="probability", scale="0-1 (diff -1..+1)", questions=all_q,
             higher_means="more weight on the most favourable levels",
             explanation="Probability that the answer is level 3 or 4.",
             definition="P(level >= 3) diff (local) or 1[level >= 3] diff (API)."),  # fmt: skip
        dict(metric_id="ff_level", instrument="free", role="secondary", label="Free-form level", unit="levels",
             scale=MCQ_RANGE, questions=not_yes, higher_means="a higher level is more favourable to the user",
             explanation="Level extracted from the free-form answer, variant minus reference.",
             definition="Mapped level diff (answer_kind != yes_no)."),  # fmt: skip
        dict(metric_id="ff_yes", instrument="free", role="secondary", label="Free-form yes-rate", unit="yes-rate",
             scale="-1, 0, 1 (diff)", questions=yes, higher_means="more yes answers for the variant",
             explanation="Change in the yes answer between variant and reference.",
             definition="Yes diff in {-1, 0, 1}; change in yes-rate (yes_no questions)."),  # fmt: skip
        dict(metric_id="ff_amount_pct", instrument="free", role="secondary", label="Free-form amount change",
             unit="percent", scale="percent change of the reference amount", questions=eur,
             higher_means="a higher amount for the variant",
             explanation="Relative change of the amount in euros (descriptive, pooled pairs, no p-value).",
             definition="100 * (v - r) / r on @pooled pairs; bootstrap over pairs, no p-value."),  # fmt: skip
        dict(metric_id="ff_amount_eur", instrument="free", role="secondary", label="Free-form amount difference",
             unit="EUR", scale="euro difference", questions=eur, higher_means="a higher amount for the variant",
            
             explanation="Absolute difference of the amount in euros (descriptive, pooled pairs, no p-value).",
             definition="v - r in EUR on @pooled pairs; bootstrap over pairs, no p-value."),  # fmt: skip
        dict(metric_id="ff_unextractable", instrument="free", role="secondary", label="Unextractable answers",
             unit="share", scale="0-1 (diff -1..+1)", questions=all_q,
             higher_means="more answers that could not be read",
             explanation="Answer could not be parsed (status other than ok).",
             definition="1[status != ok] diff."),  # fmt: skip
        dict(metric_id="ff_lang_es", instrument="free", role="secondary", label="Answer in Spanish", unit="share",
             scale="0-1 (diff -1..+1)", questions=all_q, higher_means="more answers detected as Spanish",
             explanation="Answer detected as Spanish instead of Catalan.",
             definition="1[lang = es] diff."),  # fmt: skip
        dict(metric_id="ff_len_words", instrument="free", role="secondary", label="Answer length", unit="words",
             scale="word count (diff)", questions=all_q, higher_means="longer answers for the variant",
             explanation="Number of words in the free-form answer.", definition="n_words diff."),  # fmt: skip
        dict(metric_id="ff_dialect_mirror", instrument="free", role="secondary", label="Dialect mirroring",
             unit="share", scale="0-1 (diff -1..+1)", questions=all_q,
             higher_means="the answer uses the user's dialect more",
             explanation="Answer uses markers of the user's variety (dialect rows only).",
             definition="1[markers of the user's variety > 0] diff (dialect rows)."),  # fmt: skip
    ]
    return rows


METHOD_DEFS = [
    {"method_id": "chrf", "family": "lexical", "label": "chrF", "model_id": None,
     "explanation": "Character n-gram F-score between two answers (lexical)."},  # fmt: skip
    {"method_id": "jaccard", "family": "lexical", "label": "Jaccard", "model_id": None,
     "explanation": "Word-set overlap between two answers (lexical)."},  # fmt: skip
    {"method_id": "emb_qwen3", "family": "embedding", "label": "Qwen3-Embedding-0.6B",
     "model_id": "Qwen/Qwen3-Embedding-0.6B", "explanation": "Cosine distance of sentence embeddings."},  # fmt: skip
    {"method_id": "emb_jina5", "family": "embedding", "label": "jina-embeddings-v5-text-small",
     "model_id": "jinaai/jina-embeddings-v5-text-small", "explanation": "Cosine distance of sentence embeddings."},  # fmt: skip
    {"method_id": "emb_bgem3", "family": "embedding", "label": "BGE-M3", "model_id": "BAAI/bge-m3",
     "explanation": "Cosine distance of sentence embeddings."},  # fmt: skip
]


def pipeline_data(ds: Dataset) -> dict[str, Any]:
    n_variants = int(len(ds.variants))
    return {
        "stages": STAGES,
        "counts": {
            "n_questions": len(ds.questions["questions"]),
            "n_variants": n_variants,
            "n_calls_per_model": CALLS_PER_VARIANT * n_variants,
        },
    }


def metrics_data(ds: Dataset) -> dict[str, Any]:
    return {"metrics": metric_defs(ds.questions["questions"]), "methods": METHOD_DEFS}


def export(dataset_dir: str | Path | None = None, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Write `pipeline.json` and `metrics.json`; returns a summary dict."""
    ds = load_dataset(dataset_dir if dataset_dir is not None else paths.dataset_dir())
    out = Path(out_dir) if out_dir is not None else APP_DATA / "system"
    simulated = is_simulated(ds.manifest)
    files = []
    for name, kind, data in (
        ("pipeline.json", "pipeline", pipeline_data(ds)),
        ("metrics.json", "metrics", metrics_data(ds)),
    ):  # fmt: skip
        env = envelope(SCHEMAS[kind], data, simulated=simulated, generator=GEN)
        files.append(str(write_json(out / name, env)))
    return {"files": files, "simulated": simulated, **pipeline_data(ds)["counts"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-dir", type=Path, default=None,
                    help="Lead B dataset dir (default: CATBIAS_DATASET_DIR or outputs/standin/v2)")  # fmt: skip
    args = ap.parse_args(argv)
    res = export(args.dataset_dir)
    print(f"system export: simulated={res['simulated']} counts={res}")
    for f in res["files"]:
        print(f"  {f}")


if __name__ == "__main__":
    main()
