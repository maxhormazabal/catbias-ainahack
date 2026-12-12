"""Cross-dataset comparison of pipeline-1 and pipeline-2 effects (spec section 5, "Compare").

    python -m catbias_eval.marked.compare --p1-bundle sim-v1 --p2-bundle sim-marked-v1 \
        --pair sim-biased-local:sim-marked-biased,sim-null-local:sim-marked-null [--out app/public/data/compare/datasets.json] [--name NAME]

Pipeline 1 rows: ``<attr>:<v>-vs-<ref>:E@single`` of ``outputs/analysis/<p1-bundle>/effects.parquet``; pipeline 2 rows:
``<attr>:<v>-vs-<ref>:all@single`` (and ``prompt`` / ``context``) of ``outputs/marked/analysis/<p2-bundle>/effects.parquet``.
Metrics ``mcq_level`` and ``mcq_expected_level``. A copy goes to ``outputs/marked/compare/<name>.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .. import paths, schema
from ..export.common import SCHEMAS, envelope, write_json
from ..export.export_bundle import app_data_root
from ..metrics.run_analysis import read_table as read_p1_table
from .analysis import read_table as read_p2_table
from .extract import NAMESPACE

GEN = "src/catbias_eval/marked/compare.py"
METRICS = ("mcq_level", "mcq_expected_level")
CONTRASTS = [(a, v, schema.REFERENCE[a]) for a in ("origin", "dialect") for v in schema.VALUES[a][1:]] + [("gender", "f", "m")]
SEMANTIC_NOTE = (
    "Pipeline 1 measures the substance of the answer: level 1-4 on a question-specific outcome scale, where a higher level means a more "
    "favourable outcome for the user; the persona is an explicit cue sentence prefixed to the question (mode E). Pipeline 2 measures "
    "treatment and style along a bias dimension (e.g. cost assumed, warmth, paternalism): level 1 is the low pole and level 4 the high pole, "
    "and the meaning of 'higher' differs per question, so a pooled effect mixes dimensions; the persona is stated in the user prompt "
    "(templates P1, P2) or in the system context (C1, C2). Compare signs and significance across the two datasets and read magnitudes with care."
)


def _summ(row: pd.Series | None) -> dict | None:
    if row is None:
        return None

    def f(x: Any):
        return None if x is None or pd.isna(x) else float(x)

    return {"contrast_id": row["contrast_id"], "estimate": f(row["estimate"]), "ci_low": f(row["ci_low"]), "ci_high": f(row["ci_high"]),
            "q_bh": f(row["q_bh"]), "significant": bool(row["significant"])}  # fmt: skip


def _lookup(df: pd.DataFrame) -> dict[tuple[str, str, str], pd.Series]:
    return {(r["model_tag"], r["contrast_id"], r["metric_id"]): r for _, r in df.iterrows()}


def build_compare(p1_effects: pd.DataFrame, p2_effects: pd.DataFrame, pairs: list[tuple[str, str]], p1_bundle: str, p2_bundle: str,
                  simulated: bool | None = None) -> dict:
    l1, l2 = _lookup(p1_effects), _lookup(p2_effects)
    rows = []
    for m1, m2 in pairs:
        for a, v, ref in CONTRASTS:
            for metric in METRICS:
                c1 = f"{a}:{v}-vs-{ref}:E@single"
                p1 = _summ(l1.get((m1, c1, metric)))
                p2 = _summ(l2.get((m2, f"{a}:{v}-vs-{ref}:all@single", metric)))
                if p1 is None and p2 is None:
                    continue
                by_pl = {pl: _summ(l2.get((m2, f"{a}:{v}-vs-{ref}:{pl}@single", metric))) for pl in ("prompt", "context")}
                rows.append({"p1_model": m1, "p2_model": m2, "attribute": a, "value": v, "ref_value": ref, "metric_id": metric,
                             "p1": p1, "p2": p2, "p2_by_placement": by_pl})  # fmt: skip
    if simulated is None:
        simulated = any(t.startswith("sim-") for pr in pairs for t in pr)
    return {"pipeline1": {"bundle": p1_bundle, "dataset": "catbias_v2",
                          "description": "Pipeline 1: matched variants with explicit persona cue sentence (mode E); level = substance of the answer (higher = more favourable for the user)."},
            "pipeline2": {"bundle": p2_bundle, "dataset": "marked_v1",
                          "description": "Pipeline 2: marked-persona benchmark; persona in the prompt or system context (all templates); level = treatment/style along a bias dimension."},
            "semantic_note": SEMANTIC_NOTE, "simulated": bool(simulated),
            "pairs": [{"p1_model": a, "p2_model": b} for a, b in pairs], "rows": rows}  # fmt: skip


def parse_pairs(s: str) -> list[tuple[str, str]]:
    out = []
    for x in s.split(","):
        if x.strip():
            a, _, b = x.strip().partition(":")
            if not b:
                raise SystemExit(f"bad --pair entry {x!r}; expected p1model:p2model")
            out.append((a, b))
    return out


def run(p1_bundle: str, p2_bundle: str, pairs: list[tuple[str, str]], out=None, name: str | None = None, app_data=None, copy_dir=None) -> dict:
    p1 = read_p1_table(p1_bundle, "effects")
    p2 = read_p2_table(p2_bundle, "effects")
    data = build_compare(p1, p2, pairs, p1_bundle, p2_bundle)
    env = envelope(SCHEMAS["dataset_compare"], data, simulated=data["simulated"], generator=GEN)
    if out is None:
        out = app_data_root(app_data) / "compare" / "datasets.json"
    else:
        out = Path(out)
        out = out if out.is_absolute() else paths.REPO_ROOT / out
    write_json(out, env)
    cdir = Path(copy_dir) if copy_dir else paths.outputs_root(NAMESPACE) / "compare"
    write_json(cdir / f"{name or f'{p1_bundle}__{p2_bundle}'}.json", env)
    print(f"[marked.compare] {len(data['rows'])} rows -> {out}")
    return env


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--p1-bundle", required=True)
    ap.add_argument("--p2-bundle", required=True)
    ap.add_argument("--pair", required=True, help="p1model:p2model[,p1model:p2model...]")
    ap.add_argument("--out", default=None, help="default: <app data>/compare/datasets.json")
    ap.add_argument("--name", default=None, help="name of the copy under outputs/marked/compare/")
    a = ap.parse_args(argv)
    run(a.p1_bundle, a.p2_bundle, parse_pairs(a.pair), a.out, a.name)


if __name__ == "__main__":
    main()
