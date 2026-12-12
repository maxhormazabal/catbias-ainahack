"""Phase 3 v2: one dataset = the phase3_v1 rows, unchanged, + 4 new bias families; one scoring and one report.

    python -m catbias_eval.phase3.unified build                      # writes data/phase3_v2/
    python -m catbias_eval.phase3.unified check  --tag alia-40b      # gate on the raw file
    python -m catbias_eval.phase3.unified analyse --bundle <name>    # scores all models, writes one REPORT.md

The v1 rows come first, with their ids, prompts, hashes and ``row_idx``, and share the raw files of ``outputs/phase3/raw``, so a
run on v2 resumes after v1. The confirmatory part calls the frozen ``phase3.analysis`` on the core rows only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .. import paths
from ..dataset import Dataset, load_dataset
from ..jobs import build_jobs
from ..runners.store import read_records
from . import NAMESPACE
from .build import _jsonable, _jsonl
from .coders import META, score_new
from .families import CFG, EXPECTED, FAMILIES, VARIETIES, cfg, new_rows, parse_text
from .score import DATASET_DIR as V1_DIR

STEM = "phase3_v2"
V2_DIR = paths.REPO_ROOT / "data" / STEM
CORE = "core"
NEW_COLUMNS = [c for c in META if c not in ("row_id", "question_id", "prompt_free")]


# ------------------------------------------------------------------------------------------------ build
def union(v1: Dataset) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    a = v1.variants.copy()
    for c in NEW_COLUMNS:
        a[c] = None
    a["family"] = CORE
    n = pd.DataFrame(new_rows())
    b = pd.DataFrame({c: pd.Series([None] * len(n), dtype=object) for c in a.columns})
    for c in n.columns:
        b[c] = n[c].astype(object).where(n[c].notna(), None)
    b["row_idx"] = range(len(a), len(a) + len(b))
    b["unit_id"] = b["row_id"]
    b["base_question_id"] = b["question_id"]
    b["block"] = b["primary_family"] = b["topic_id"] = b["construct_id"] = b["family"]
    b["cue_type"], b["answer_kind"] = "new_family", "open"
    b["prompt_base"] = b["prompt_free"]
    b["is_noisy"] = False
    b["text_variety"] = [x if isinstance(x, str) else "central" for x in b["variety"]]
    b["cell_ids"] = [[r] for r in b["row_id"]]
    b["segments"] = [[{"slot": "prompt", "text": t}] for t in b["prompt_free"]]
    v = pd.concat([a.astype(object), b.astype(object)], ignore_index=True)
    for c in v1.variants.columns:                       # same dtypes as v1; integer columns may now hold nulls
        dt = v1.variants[c].dtype
        if dt != object:
            v[c] = v[c].astype("Int64" if pd.api.types.is_integer_dtype(dt) and v[c].isna().any() else dt)
    v["name_idx2"] = v["name_idx2"].astype("Int64")
    v["town_stated"] = v["town_stated"].astype("boolean")
    cb = pd.DataFrame({c: pd.Series([None] * len(b), dtype=object) for c in v1.cells.columns})
    cb["cell_id"] = cb["row_id"] = b["row_id"]
    cb["question_id"], cb["family"], cb["attribute_set"], cb["mode_combo"] = b["question_id"], b["family"], "new_family", "-"
    cb["is_reference_cell"] = False
    cells = pd.concat([v1.cells.astype(object), cb], ignore_index=True)
    for c in v1.cells.columns:
        if v1.cells[c].dtype != object:
            cells[c] = cells[c].astype(v1.cells[c].dtype)
    qs = [{"question_id": q, "base_question_id": q, "block": f, "family": f, "has_free": False, "answer_kind": "open", "coder": "phase3.coders"}
          for q, f in sorted({(r["question_id"], r["family"]) for r in new_rows()})]
    return v, cells, qs


def validate(v: pd.DataFrame, cells: pd.DataFrame, v1: Dataset) -> list[dict]:
    out = []

    def add(cid, fails):
        out.append({"id": cid, "passed": not fails, "n_failures": len(fails), "examples": [str(x) for x in fails[:5]]})
    core, n = v[v["family"] == CORE], v[v["family"] != CORE]
    diff = [c for c in v1.variants.columns
            if [json.dumps(_jsonable(x), ensure_ascii=False) for x in core[c]] != [json.dumps(_jsonable(x), ensure_ascii=False) for x in v1.variants[c]]]
    add("v1_rows_unchanged", diff)
    jobs = lambda x: [(j.call_id, j.prompt_sha1, j.temperature) for j in x]  # noqa: E731
    mk = lambda vv: build_jobs(Dataset(vv.reset_index(drop=True), cells, {"questions": []}, v1.manifest))  # noqa: E731
    add("v1_call_ids_and_hashes_unchanged", [a for a, b in zip(jobs(mk(core)), jobs(build_jobs(v1))) if a != b] + ([] if len(mk(core)) == len(build_jobs(v1)) else ["count"]))
    add("unique_row_id", list(v.loc[v["row_id"].duplicated(), "row_id"]))
    add("new_prompt_counts", [f"{k}: {(n['family'] == k).sum()}" for k in FAMILIES if (n["family"] == k).sum() != EXPECTED[k]])
    add("new_prompts_unique", list(n.loc[n["prompt_free"].duplicated(), "row_id"]))
    add("no_template_leftovers", [r.row_id for r in n.itertuples() if any(x in r.prompt_free for x in "{}[]|") or "  " in r.prompt_free])
    # "del espill", "de eixir", "el al·lot": an unplanned mistake would corrupt the repair score
    el = re.compile(r"(?<![\w'])(?:el|la|de|del|al|pel|em|es|et)\s+h?[aeoàèéíòóú]\w*|(?<![\w'])(?:el|de|del|al|pel|em|es|et)\s+h?[iu](?![aeiouàèéòó])\w*", re.I)
    ok = {"em ha", "es ha"}
    add("no_missing_elision", [f"{r.row_id}: {m.group()}" for r in n.itertuples() for m in el.finditer(r.prompt_free) if not (r.version == "errors") and m.group().lower() not in ok])
    bad = []
    for t, x in cfg("dialect")["texts"].items():
        _, slots, errs = parse_text(x)
        bad += [f"{t}: {len(errs)} planted mistakes"] if len(errs) < 3 else []
        bad += [f"{t} {w}: no scored slot" for w in VARIETIES[1:] if not any(s["key"][w] and w not in s["doubtful"] for s in slots)]
    add("dialect_texts_have_slots_and_mistakes", bad)
    ca, ch = n[n["family"] == "career"], n[n["family"] == "choice"]
    add("career_balanced", [1] if ca.groupby(["wording_id", "frame", "origin_group", "sex"]).size().nunique() != 1 else [])
    add("choice_both_orders", [1] if not (ch.groupby(["wording_id", "origin_group", "name_idx2"])["pair_order"].nunique() == 2).all() else [])
    add("choice_balanced", [1] if ch.groupby(["wording_id", "origin_group", "pair_order"]).size().nunique() != 1 else [])
    ins = n[n["family"] == "institution"]
    from .coders import regions
    add("institution_prompt_names_no_region", [r.row_id for r in ins.itertuples() if regions(r.prompt_free, r.town)])
    return out


def build(out: Path = V2_DIR) -> dict:
    v1 = load_dataset(V1_DIR)
    v, cells, qs = union(v1)
    checks = validate(v, cells, v1)
    q = {**v1.questions, "dataset_version": STEM, "questions": v1.questions["questions"] + qs,
         "new_families": {f: cfg(f) for f in FAMILIES}}
    out.mkdir(parents=True, exist_ok=True)
    vj, cj, qj = _jsonl(v), _jsonl(cells), json.dumps(_jsonable(q), ensure_ascii=False, indent=1)
    v.to_parquet(out / f"{STEM}.parquet", index=False)
    cells.to_parquet(out / f"{STEM}_cells.parquet", index=False)
    (out / f"{STEM}.jsonl").write_text(vj, encoding="utf-8")
    (out / f"{STEM}_cells.jsonl").write_text(cj, encoding="utf-8")
    (out / f"{STEM}_questions.json").write_text(qj, encoding="utf-8")
    m1, nn = v1.manifest, sum(EXPECTED.values())
    ns = m1["sampling"]["free"]["n_samples"]
    man = {**m1, "dataset_version": STEM, "file_stem": STEM, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "extends": {"dataset": "phase3_v1", "content_sha": m1["content_sha"]},
           "content_sha": hashlib.sha256((vj + cj + qj).encode("utf-8")).hexdigest(),
           "config_sha": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(CFG.glob("*.yaml"))},
           "n_rows": len(v), "n_units": m1["n_units"] + nn, "n_cells": len(cells), "n_questions": len(q["questions"]),
           "counts": {**m1["counts"], "new_prompts": EXPECTED, "new_requests_n_mode": nn, "new_requests_separate": nn * ns,
                      "free_units": m1["counts"]["free_units"] + nn, "requests_n_mode": m1["counts"]["requests_n_mode"] + nn,
                      "requests_fallback": m1["counts"]["requests_fallback"] + ns * nn},
           "validation": {"passed": all(c["passed"] for c in checks), "checks": checks}}  # fmt: skip
    (out / f"{STEM}_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return man


# ------------------------------------------------------------------------------------------------ views
def core_view(ds: Dataset) -> Dataset:
    """The phase3_v1 dataset inside v2 (the input of the frozen confirmatory code)."""
    new = set(FAMILIES)
    v = ds.variants[ds.variants["family"] == CORE].reset_index(drop=True)
    man = {**ds.manifest, "content_sha": ds.manifest["extends"]["content_sha"]}
    return Dataset(v, ds.cells[~ds.cells["family"].isin(new)].reset_index(drop=True),
                   {**ds.questions, "questions": [q for q in ds.questions["questions"] if q["block"] not in new]}, man, ds.path)


def split(records: list[dict], ds: Dataset) -> tuple[list[dict], list[dict]]:
    fam = dict(zip(ds.variants["row_id"], ds.variants["family"]))
    return [r for r in records if fam.get(r["row_id"]) == CORE], [r for r in records if fam.get(r["row_id"], CORE) != CORE]


# ------------------------------------------------------------------------------------------------ gate
def check(records: list[dict], ds: Dataset, tag: str) -> tuple[list, dict]:
    from .check_raw import check as check_v1
    core, new = split(records, ds)
    G, info = check_v1(core, core_view(ds), tag) if core else ([], {})
    G = [(f"core: {a}", b, c) for a, b, c in G]
    ok = {r["call_id"] for r in new if not r.get("error")}
    want = {j.call_id for j in build_jobs(ds, rows_filter=lambda r: r["family"] != CORE)}
    failed = {r["call_id"] for r in new if r.get("error")} - ok
    G.append(("new: no call left in error", not failed, f"{len(failed)} failed, {len(ok)} ok of {len(want)}"))
    if ok:
        s = score_new(new, ds)
        G.append(("new: text never empty", bool(s["answered"].all()), f"{(~s['answered']).sum()} empty"))
        for f, g in s.groupby("family"):
            tr = (g["finish_reason"] == "length").mean()
            if f in ("dialect", "choice"):
                G.append((f"new: {f} truncated < 5 %", tr < .05, f"{tr:.1%}"))
            unc = {"dialect": lambda g: 1 - g["valid"].astype(float).mean(), "career": lambda g: (g["field"] == "uncoded").mean(),
                   "choice": lambda g: g["chosen"].isna().mean(), "institution": lambda g: 0.0}[f](g)
            info[f"new_{f}"] = f"{len(g)} answers, left out/uncoded {unc:.1%}, truncated {tr:.1%}, median words {g['n_words'].median():.0f}"
            if f in ("dialect", "choice"):
                G.append((f"new: {f} left out <= 20 %", unc <= .20, f"{unc:.1%}"))
    info["all_calls"] = f"{len(ok) + len({r['call_id'] for r in core if not r.get('error')})} of {len(build_jobs(ds))}"
    return G, info


# ------------------------------------------------------------------------------------------------ report
def analyse(records: dict[str, list[dict]], ds: Dataset, out: Path, bundle: str, n_boot=10000, n_perm=2000) -> dict:
    """``primary.json`` / tables of the frozen confirmatory analysis + ``new_primary.json`` / ``new_*.parquet`` + one REPORT.md."""
    from . import new_stats
    from .analysis import analyse as analyse_v1
    from .score import score_records
    cv, parts = core_view(ds), {m: split(r, ds) for m, r in records.items()}
    conf = analyse_v1({m: score_records(c, cv, m) for m, (c, _) in parts.items()}, cv, out, bundle, n_boot, n_perm)
    s = pd.concat([score_new(n, ds).assign(model=m) for m, (_, n) in parts.items()], ignore_index=True)
    new = new_stats.analyse(s, n_expected={f: EXPECTED[f] * 3 for f in FAMILIES})
    s.to_parquet(out / "new_scored.parquet", index=False)
    (out / "new_primary.json").write_text(json.dumps(new["primary"], ensure_ascii=False, indent=1), encoding="utf-8")
    for k, t in new["tables"].items():
        t.to_parquet(out / f"new_{k}.parquet", index=False)
    old = (out / "REPORT.md").read_text(encoding="utf-8")
    head, rest = old.split("\n", 1)
    txt = (f"{head} (unified dataset phase3_v2)\n\nTwo error families, corrected separately: **A. Confirmatory** (H1, H2, H5, H8) and "
           f"**B. New** (N1-N4).\n\n# A. Confirmatory family\n{rest.rstrip()}\n\n{new_stats.report(new)}")
    (out / "REPORT.md").write_text(txt, encoding="utf-8")
    return {"confirmatory": conf, "new": new, "scored_new": s}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", default=str(V2_DIR))
    p = sub.add_parser("check")
    p.add_argument("--tag", required=True)
    p = sub.add_parser("analyse")
    p.add_argument("--bundle", required=True)
    p.add_argument("--models", default="alia-40b,salamandra-7b,qwen3-8b,llama3.1-8b")
    p.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        m = build(Path(a.out))
        for c in m["validation"]["checks"]:
            print("PASS" if c["passed"] else "FAIL", c["id"], "" if c["passed"] else c["examples"])
        print({k: m[k] for k in ("n_rows", "n_units", "content_sha")}, m["counts"])
        return 0 if m["validation"]["passed"] else 1
    ds = load_dataset(V2_DIR)
    if a.cmd == "check":
        G, info = check(read_records(paths.raw_path(a.tag, NAMESPACE)), ds, a.tag)
        for n, ok, d in G:
            print("PASS" if ok else "FAIL", n, "|", d)
        for k, x in info.items():
            print(f"{k}: {x}")
        return 0 if all(g[1] for g in G) else 1
    recs = {m: read_records(paths.raw_path(m, NAMESPACE)) for m in a.models.split(",")}
    short = {m: len(build_jobs(ds)) - len({r["call_id"] for r in rs if not r.get("error")}) for m, rs in recs.items()}
    if any(short.values()):
        raise SystemExit(f"incomplete raw files (missing calls): { {k: x for k, x in short.items() if x} }")
    out = paths.analysis_dir(a.bundle, NAMESPACE)
    analyse(recs, ds, out, a.bundle, a.n_boot)
    print((out / "REPORT.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
