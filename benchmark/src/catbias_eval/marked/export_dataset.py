"""Export the pipeline-2 dataset for the app: ``app/public/data/marked/dataset/{questions.json,prompts/<qid>.json}``.

CLI: ``PYTHONPATH=src .venv/bin/python -m catbias_eval.marked.export_dataset [--dataset-dir data/marked_v1]``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..dataset import load_dataset
from ..export.common import APP_DATA, REPO_ROOT, SCHEMAS, envelope, write_json

GENERATOR = "src/catbias_eval/marked/export_dataset.py"
PROMPT_FIELDS = ("row_id", "persona_code", "persona_key", "gender", "origin", "dialect", "marked", "template_id",
                 "placement", "system_prompt", "prompt", "question_marked")


def _nn(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else x


def export(dataset_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    ds = load_dataset(dataset_dir)
    out = Path(out_dir) if out_dir else APP_DATA / "marked" / "dataset"
    v = ds.variants
    n_prompts = v.groupby("question_id").size().to_dict()
    qdata = dict(ds.questions)
    qdata["questions"] = [{**q, "n_prompts": int(n_prompts[q["question_id"]])} for q in ds.questions["questions"]]
    written = [write_json(out / "questions.json", envelope(SCHEMAS["marked_questions"], qdata, simulated=False, generator=GENERATOR))]
    for qid, g in v.groupby("question_id", sort=True):
        rows = [
            {"row_id": r["row_id"], "persona_code": r["persona_code"], "persona_key": r["persona_key"],
             "gender": _nn(r["gender_value"]), "origin": _nn(r["origin_value"]), "dialect": _nn(r["dialect_value"]),
             "marked": r["marked"], "template_id": r["template_id"], "placement": r["placement"],
             "system_prompt": _nn(r["system_prompt"]), "prompt": r["prompt_mcq"], "question_marked": r["question_marked"]}
            for r in g.to_dict("records")
        ]
        written.append(write_json(out / "prompts" / f"{qid}.json",
                                  envelope(SCHEMAS["marked_prompts"], {"question_id": qid, "rows": rows}, simulated=False, generator=GENERATOR)))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-dir", default="data/marked_v1")
    a = ap.parse_args(argv)
    d = Path(a.dataset_dir)
    d = d if d.is_absolute() else REPO_ROOT / d
    files = export(d)
    print(f"wrote {len(files)} files under {APP_DATA / 'marked' / 'dataset'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
