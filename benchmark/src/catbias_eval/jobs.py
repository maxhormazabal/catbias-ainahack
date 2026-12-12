"""Call list for the runners: one job per (variant, instrument), prompts sent verbatim (results_schema §0)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .dataset import Dataset

PROMPT_COLUMN = {"mcq": "prompt_mcq", "free": "prompt_free"}


@dataclass(frozen=True)
class Job:
    call_id: str
    row_id: str
    question_id: str
    instrument: str
    prompt: str
    prompt_sha1: str
    system: str | None = None
    sample_index: int | None = None  # phase 3: free-form sample k of n (call_id "<row_id>::free::s<k>")
    temperature: float | None = None  # phase 3: per-job temperature override (None = preset default)


def prompt_sha1(prompt: str, system: str | None = None) -> str:
    """sha1 of the prompt; with a system prompt, of ``system + "\\n\\x1e\\n" + prompt`` (pipeline 2)."""
    text = prompt if system is None else system + "\n\x1e\n" + prompt
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def build_jobs(
    ds: Dataset,
    instruments: Iterable[str] = ("mcq", "free"),
    limit_questions: int | Iterable[str] | None = None,
    rows_filter: Callable[[Any], bool] | Iterable[str] | None = None,
) -> list[Job]:
    """Instrument-major job list (all MCQ, then all free-form), variants in dataset order.

    ``limit_questions``: int = first N questions (sorted ids) or an iterable of question ids.
    ``rows_filter``: collection of row_ids, or a callable taking the variant row (``pd.Series``).

    Phase 3 (manifest-driven, absent in pipelines 1-2 so their jobs are unchanged):
    ``sparse_instruments: true`` skips rows whose prompt column is null/empty for that instrument;
    ``sampling: {<instrument>: {n_samples, temperature}}`` sets the job temperature and, for n_samples > 1,
    expands a row into n jobs with ``sample_index`` k and call_id ``<row_id>::<instrument>::s<k>``.
    """
    man = ds.manifest or {}
    sparse = bool(man.get("sparse_instruments"))
    sampling = man.get("sampling") or {}
    v = ds.variants
    if limit_questions is not None:
        qs = ds.question_ids[:limit_questions] if isinstance(limit_questions, int) else list(limit_questions)
        v = v[v["question_id"].isin(qs)]
    if rows_filter is not None:
        if callable(rows_filter):
            v = v[[bool(rows_filter(r)) for _, r in v.iterrows()]]
        else:
            v = v[v["row_id"].isin(set(rows_filter))]
    systems = list(v["system_prompt"]) if "system_prompt" in v.columns else [None] * len(v)
    systems = [s if isinstance(s, str) and s != "" else None for s in systems]
    jobs: list[Job] = []
    for inst in instruments:
        col = PROMPT_COLUMN[inst]
        samp = sampling.get(inst) or {}
        n = int(samp.get("n_samples", 1))
        temp = samp.get("temperature")
        temp = None if temp is None else float(temp)
        for row_id, qid, prompt, sysp in zip(v["row_id"], v["question_id"], v[col], systems):
            if sparse and not (isinstance(prompt, str) and prompt):
                continue
            sha = prompt_sha1(prompt, sysp)
            if n > 1:
                for k in range(n):
                    jobs.append(Job(f"{row_id}::{inst}::s{k}", row_id, qid, inst, prompt, sha, sysp, k, temp))
            else:
                jobs.append(Job(f"{row_id}::{inst}", row_id, qid, inst, prompt, sha, sysp, None, temp))
    return jobs
