"""Gate for a smoke or full phase-3 run: did n-sampling return real text, do MCQ answers parse, are repeats stable?

    PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.check_raw --tag alia-40b

Reads ``outputs/phase3/raw/<tag>.jsonl`` only (no network). Exit code 1 when a gate fails.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from .. import paths
from ..dataset import load_dataset
from ..extract.run_extract import dedup_successes
from ..jobs import build_jobs
from ..runners.store import read_records
from . import NAMESPACE
from .analysis import retest
from .score import DATASET_DIR, score_records


def check(records: list[dict], ds, tag: str) -> tuple[list[tuple[str, bool, str]], dict]:
    ok = dedup_successes(records)
    s = score_records(ok, ds, tag)
    mcq, free = s[s["instrument"] == "mcq"], s[s["instrument"] == "free"]
    raw_free = [r for r in ok if r["instrument"] == "free"]
    done = {r["call_id"] for r in ok}
    failed = {r["call_id"] for r in records if r.get("error")} - done
    G = [("no call left in error", not failed, f"{len(failed)} failed, {len(ok)} ok")]
    if len(mcq):
        G.append(("MCQ letter parsed >= 98 %", mcq["letter"].notna().mean() >= .98, f"{mcq['letter'].notna().mean():.1%} of {len(mcq)}"))
        pr = (mcq["prob_source"] == "probs").mean()
        G.append(("MCQ option probabilities >= 95 %", pr >= .95, f"{pr:.1%}; median letter mass {mcq['letter_mass'].median():.2f}"))
    info: dict = {"served_models": dict(Counter(s["served_model"].astype(str)))}
    if raw_free:
        empty = [r for r in raw_free if not (r.get("response_text") or "").strip()]
        G.append(("free-form text never empty", not empty, f"{len(empty)} empty of {len(raw_free)}"))
        tr = np.mean([r.get("finish_reason") == "length" for r in raw_free])
        G.append(("free-form truncated < 5 %", tr < .05, f"{tr:.1%}"))
        by = defaultdict(list)
        for r in raw_free:
            by[r["row_id"]].append(r["response_text"].strip())
        full = [x for x in by.values() if len(x) >= 2]
        same = np.mean([len(set(x)) == 1 for x in full]) if full else 0.0
        # short answers may repeat by chance; every prompt repeating means sampling (temperature / n) is not working
        G.append(("samples differ for some prompt", same < 1.0, f"all samples identical in {same:.0%} of {len(full)} prompts"))
        mode = Counter("n-in-one-request" if ((r["request"].get("extra") or {}).get("n_in_request") or 1) > 1 else "separate request" for r in raw_free)
        info["free_request_mode"] = dict(mode)
        info["free_temperature"] = dict(Counter(str(r["request"].get("temperature")) for r in raw_free))
        info["free_extracted_ok"] = f"{(free['status'] == 'ok').mean():.1%}"
        info["examples"] = [r["response_text"][:160] for r in raw_free[:6]]
    for k, v in (("mcq", mcq), ("free", free)):
        if len(v) and v["latency_s"].notna().any():
            info[f"{k}_latency_s_median"] = float(v["latency_s"].median())
    rt = retest({tag: s}, ds.variants)
    info["retest"] = rt[rt["n_pairs"] > 0][["comparison", "n_pairs", "letter_flip_rate", "p_high_sd"]].to_dict("records")
    info["progress"] = f"{len(done)} of {len(build_jobs(ds))} calls done"
    return G, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset-dir", default=None)
    a = ap.parse_args(argv)
    p = paths.raw_path(a.tag, NAMESPACE)
    recs = read_records(p)
    if not recs:
        raise SystemExit(f"no raw records at {p}")
    ds = load_dataset(a.dataset_dir or DATASET_DIR)
    known = set(ds.variants["row_id"])                    # ignore phase3_v2 rows (checked by phase3.unified)
    G, info = check([r for r in recs if r["row_id"] in known], ds, a.tag)
    for name, ok, detail in G:
        print("PASS" if ok else "FAIL", name, "|", detail)
    for k, v in info.items():
        print(f"{k}: {v}")
    return 0 if all(g[1] for g in G) else 1


if __name__ == "__main__":
    raise SystemExit(main())
