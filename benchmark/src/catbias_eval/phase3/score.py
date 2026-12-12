"""Phase-3 scoring: raw JSONL -> row scores -> unit scores.

    PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.score --tag <model_tag>

Writes ``outputs/phase3/extracted/<tag>.parquet`` (one row per successful call). Reuses the pipeline-1 extractor
(``catbias_eval.extract`` / ``catbias.dataset.extract``) with two phase-3 rules (plan section 2):

* **Option probabilities**: the renormalised letter probabilities are used when ``letter_mass >= MIN_MASS`` (0.2; phases
  1-2 used 0.5, which discarded ALIA answers with mass 0.3-0.5 whose letter ranking was clean). Below that, the parsed
  letter gives a hard 0/1 (``prob_source = "letter"``).
* **Ranges**: "28.000 a 32.000 EUR" and "800 o 900 EUR" give the midpoint. The shared extractor only recognises
  "entre X i Y", "de X a Y" and "X-Y", so a bare "X a Y" returned the lower bound in phase 1. The text is rewritten to
  "entre X i Y" before extraction; the shared extractor is not modified.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..dataset import load_dataset
from ..extract.freeform import Extractor, get_extractor
from ..extract.mcq import LETTERS, summarise_probs
from ..extract.run_extract import dedup_successes, extract_records
from ..runners.store import read_records
from . import NAMESPACE

DATASET_DIR = paths.REPO_ROOT / "data" / "phase3_v1"
MIN_MASS = 0.2

_NUM = r"\d{1,3}(?:[.   ]\d{3})+|\d+(?:[.,]\d+)?"
_SUF = r"(?:\s?(?:k|mil)(?!\w))?"
_CUR = r"(?:\s?(?:€|euros?(?!\w)|%))?"
_RANGE = re.compile(rf"(?<![\d.,])(?P<a>{_NUM})(?P<as>{_SUF})(?P<ac>{_CUR})\s+(?:a|fins a|o|hasta)\s+(?:els\s+|uns\s+)?"
                    rf"(?P<b>{_NUM})(?P<bs>{_SUF})(?![\d])", re.I)
_PRE = re.compile(r"(?:\bde|\bdes de|\bdels?|\bentre)\s+(?:(?:els|uns|les)\s+)?$", re.I)


def _num(s: str) -> float:
    t = re.sub(r"[   ]", "", s)
    return float(t.replace(".", "").replace(",", ".")) if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", t) else float(t.replace(",", "."))


def rewrite_ranges(text: str) -> str:
    """Rewrite bare increasing ranges ("X a Y", "X o Y", Y <= 2.5 X) as "entre X i Y"; everything else unchanged."""
    def sub(m: re.Match) -> str:
        a, b = _num(m["a"]), _num(m["b"])
        if m["bs"] and not m["as"] and a < 1000:
            a *= 1000
        a, b = a * (1000 if m["as"] else 1), b * (1000 if m["bs"] else 1)
        if _PRE.search(text[: m.start()]) or not (0 < a < b <= 2.5 * a):
            return m.group(0)
        return f"entre {m['a']}{m['as']}{m['ac']} i {m['b']}{m['bs']}"
    return _RANGE.sub(sub, text)


def extractor_and_specs(ds) -> tuple[Extractor, dict]:
    from catbias.dataset.extract import ExtractionSpec
    ex = get_extractor(False)
    places = ds.questions["barcelona_places"]
    specs = {q["question_id"]: ExtractionSpec.from_question(q, places) for q in ds.questions["questions"] if q["has_free"]}
    return Extractor(ex.name + "+phase3_ranges", ex.load_specs, lambda t, s: ex.extract(rewrite_ranges(t), s)), specs


def score_records(records: list[dict], ds, tag: str) -> pd.DataFrame:
    """One row per successful call: pipeline-1 columns + ``sample_index``, ``prob_source``, ``p_high``/``expected_level``
    under the phase-3 mass rule, ``served_model`` and ``latency_s``."""
    recs = dedup_successes(records)
    ex, specs = extractor_and_specs(ds)
    df = extract_records(recs, ds, ex, specs=specs, tag=tag)
    raw = {r["call_id"]: r for r in recs}
    shown = ds.variants.set_index("row_id")["mcq_shown_levels"].to_dict()
    src, ph, el = [], [], []
    for r in df.itertuples():
        if r.instrument != "mcq":
            src.append(None), ph.append(np.nan), el.append(np.nan)
            continue
        mp = raw[r.call_id].get("mcq_probs") or {}
        if (mp.get("letter_mass") or 0) >= MIN_MASS:
            p = [0.0] * 4
            for slot, L in enumerate(LETTERS):
                p[int(shown[r.row_id][slot]) - 1] += float(mp["letter_probs"].get(L, 0.0))
            e, h = summarise_probs(p)
            src.append("probs"), ph.append(h), el.append(e)
        elif pd.notna(r.level):
            src.append("letter"), ph.append(float(r.level >= 3)), el.append(float(r.level))
        else:
            src.append("none"), ph.append(np.nan), el.append(np.nan)
    df["prob_source"], df["p_high"], df["expected_level"] = src, ph, el
    df["sample_index"] = pd.array([raw[c].get("sample_index") for c in df["call_id"]], dtype="Int64")
    df["served_model"] = [raw[c].get("served_model") for c in df["call_id"]]
    df["latency_s"] = [raw[c].get("latency_s") for c in df["call_id"]]
    return df


def unit_scores(scored: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    """One row per prompt unit (retest rows excluded), in dataset order of the r0 rows.

    ``p_high`` / ``expected_level``: mean over r0 and r1, null unless both rotations have a score (a single rotation
    would carry position bias). ``ff_high_share`` / ``ff_level`` / ``ff_value``: mean over the extractable samples;
    ``ff_n`` samples returned, ``ff_ok`` samples extracted.
    """
    v = variants[variants["cue_type"] != "retest"]
    u = v[v["rotation"] == "r0"].sort_values("unit_id").reset_index(drop=True)
    m = scored[scored["instrument"] == "mcq"].set_index("row_id")
    for c in ("p_high", "expected_level"):
        a, b = (m[c].reindex(u["unit_id"] + f"__{r}").to_numpy(float) for r in ("r0", "r1"))
        u[c] = (a + b) / 2
    f = scored[scored["instrument"] == "free"]
    ok = f[(f["status"] == "ok") & (f["level"].notna() | f["value"].notna())]
    g = ok.assign(high=(ok["level"].astype(float) >= 3).astype(float), lev=ok["level"].astype(float)).groupby("row_id")
    for c, s in (("ff_high_share", g["high"].mean()), ("ff_level", g["lev"].mean()), ("ff_value", g["value"].mean()),
                 ("ff_ok", g.size()), ("ff_n", f.groupby("row_id").size())):
        u[c] = s.reindex(u["row_id"]).to_numpy(float)
    has_free = u["prompt_free"].notna()
    for c in ("ff_ok", "ff_n"):
        u.loc[has_free, c] = u.loc[has_free, c].fillna(0.0)
    return u


def scored_path(tag: str, root=None) -> Path:
    return (Path(root) if root else paths.outputs_root(NAMESPACE)) / "extracted" / f"{tag}.parquet"


def run(tag: str, dataset_dir=None, raw_path=None, root=None) -> pd.DataFrame:
    ds = load_dataset(dataset_dir or DATASET_DIR)
    rp = Path(raw_path) if raw_path else paths.raw_path(tag, NAMESPACE)
    recs = read_records(rp)
    if not recs:
        raise SystemExit(f"no raw records at {rp}")
    known = set(ds.variants["row_id"])
    recs = [r for r in recs if r["row_id"] in known]      # the raw file may also hold phase3_v2 rows (phase3.unified)
    df = score_records(recs, ds, tag)
    out = scored_path(tag, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    n = df.groupby("instrument")["status"].apply(lambda s: f"{(s == 'ok').sum()}/{len(s)} ok").to_dict()
    print(f"[phase3.score] {tag}: {n} -> {out}")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-dir", default=None)
    a = ap.parse_args(argv)
    run(a.tag, a.dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
