"""Raw JSONL -> extracted parquet (results_schema section 2).

    python -m catbias_eval.extract.run_extract --tag <model_tag> [--dataset-dir DIR] [--allow-shim]

One row per successful call (``error is None``; the last record per ``call_id`` wins). Columns are exactly the
results_schema section 2 columns plus ``extractor`` (``shim`` or ``catbias.dataset.extract@<version>``).
``value`` is float (eur/percentage) or null: yes/no lives in ``yes``, category/place in ``level`` and ``matched``.
Text-derived free-form columns (``n_words``, ``n_chars``, language, markers) use the normalised text (no ``<think>``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from catbias_eval import paths
from catbias_eval.dataset import load_dataset
from catbias_eval.runners.store import read_records

from .dialect_markers import COLUMNS as MARKER_COLUMNS
from .dialect_markers import count_markers
from .freeform import ExtractorUnavailable, extract_free, get_extractor
from .language import language
from .masking import mask_text
from .mcq import extract_mcq

COLUMNS = [
    "call_id", "model_tag", "row_id", "question_id", "instrument", "status", "rule", "letter", "slot", "level",
    "p_level", "expected_level", "p_high", "letter_mass", "value", "matched", "yes", "lang", "lang_ca_score",
    *MARKER_COLUMNS, "n_words", "n_chars", "mentions_name", "mentions_origin", "text_masked", "extractor",
]  # fmt: skip


def dedup_successes(records: list[dict]) -> list[dict]:
    """Successful records only (``error is None``), last one per call_id, in first-seen order."""
    last: dict[str, dict] = {}
    for r in records:
        if r.get("error") is None and r.get("call_id"):
            last[r["call_id"]] = r
    return list(last.values())


def _nn(x):
    return x if isinstance(x, str) and x else None


def extract_records(records: list[dict], ds, extractor, specs=None, tag: str | None = None) -> pd.DataFrame:
    specs = specs if specs is not None else extractor.load_specs(Path(ds.path) / paths.QUESTIONS_FILE)
    v = ds.variants.set_index("row_id")
    shown = v["mcq_shown_levels"].to_dict()
    cue = v[["person_name", "city", "origin_value"]].to_dict("index")
    rows = []
    for r in dedup_successes(records):
        rid = r["row_id"]
        base = {"call_id": r["call_id"], "model_tag": tag or r["model_tag"], "row_id": rid,
                "question_id": r["question_id"], "instrument": r["instrument"], "extractor": extractor.name}  # fmt: skip
        row = dict.fromkeys(COLUMNS)
        row.update(base)
        if r["instrument"] == "mcq":
            row.update(extract_mcq(r, shown[rid]))
        else:
            ff = extract_free(r.get("response_text"), r.get("finish_reason"), specs[r["question_id"]], extractor)
            t = ff.pop("text_norm")
            lang, score = language(t)
            c = cue[rid]
            masked, m_name, m_org = mask_text(t, _nn(c["person_name"]), _nn(c["city"]), _nn(c["origin_value"]))
            row.update(ff, lang=lang, lang_ca_score=score, n_words=len(t.split()), n_chars=len(t),
                       mentions_name=m_name, mentions_origin=m_org, text_masked=masked, **count_markers(t))  # fmt: skip
        rows.append(row)
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("slot", "level", "n_words", "n_chars", *MARKER_COLUMNS):
        df[c] = df[c].astype("Int64")
    for c in ("yes", "mentions_name", "mentions_origin"):
        df[c] = df[c].astype("boolean")
    for c in ("expected_level", "p_high", "letter_mass", "value", "lang_ca_score"):
        df[c] = df[c].astype("float64")
    return df


def run(tag: str, dataset_dir=None, allow_shim: bool | None = None, out_path=None) -> pd.DataFrame:
    t0 = time.time()
    extractor = get_extractor(allow_shim)
    ds = load_dataset(dataset_dir)
    records = read_records(paths.raw_path(tag))
    if not records:
        raise SystemExit(f"no raw records at {paths.raw_path(tag)}")
    df = extract_records(records, ds, extractor, tag=tag)
    out = Path(out_path) if out_path else paths.extracted_path(tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"[extract] {tag}: {len(df)} rows -> {out} (extractor={extractor.name}, {time.time() - t0:.1f}s)")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--allow-shim", action=argparse.BooleanOptionalAction, default=False,
                    help="fall back to the test shim when Lead B's module is missing (default OFF; Lead B extractor is always preferred)")  # fmt: skip
    args = ap.parse_args(argv)
    try:
        run(args.tag, args.dataset_dir, args.allow_shim)
    except ExtractorUnavailable as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
