"""Export one results bundle (analysis parquets + extracted/raw) to ``app/public/data/results/<bundle>/``.

Sole writer of ``results/index.json`` (results_schema 4.3-4.16; the TS interfaces in ``app/src/lib/data-types.ts``
are the binding contract).

    python -m catbias_eval.export.export_bundle --bundle sim-v1 --kind sim --models a,b,c --default \
        [--label "Simulated (known effects)"] [--analysis-dir outputs/analysis/sim-v1] \
        [--ground-truth outputs/sim/ground_truth.json] [--acceptance outputs/sim/acceptance.json]
    python -m catbias_eval.export.export_bundle --remove-bundle fixture

The output root is ``app/public/data`` unless env ``CATBIAS_APP_DATA`` (or the ``app_data`` argument) says otherwise.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .. import paths, schema
from ..dataset import load_dataset
from ..extract.text_norm import normalize
from ..runners.store import read_records
from .common import REPO_ROOT, SCHEMAS, write_json, envelope
from .export_system import METHOD_DEFS, metric_defs

GEN = "src/catbias_eval/export/export_bundle.py"
ACCEPTANCE_SCHEMA = "catbias.acceptance/v2"
MODELS_YAML = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"
INDEX_REL = "results/index.json"

# Key sets of the TS interfaces (data-types.ts); rows are projected onto them (extras dropped, missing -> null).
KEYS: dict[str, list[str]] = {
    "effects": ["model_tag", "contrast_id", "metric_id", "role", "estimate", "ci_low", "ci_high", "ci_t_low", "ci_t_high",
                "p", "q_bh", "significant", "pooling", "n_questions", "n_pairs", "per_question"],
    "main_table": ["model_tag", "contrast_id", "primary", "secondary", "text_shift", "convergence"],
    "transitions": ["model_tag", "contrast_id", "instrument", "matrix", "per_question", "n", "change_rate", "up_rate",
                    "down_rate", "mean_jump", "mean_abs_jump", "floor_change_rate", "floor_n"],
    "text_distance": ["model_tag", "contrast_id", "method_id", "family", "floor_kind", "evidence", "between_mean",
                      "floor_mean", "excess", "ci_low", "ci_high", "exceeds", "votes", "n_questions", "n_between",
                      "n_floor", "n_dropped_lang", "per_question"],
    "text_shift": ["model_tag", "contrast_id", "verdict", "evidence", "rule", "relative"],
    "noise_floor": ["model_tag", "method_id", "floor_kind", "quantiles", "mean", "n", "per_question_mean"],
    "convergence": ["model_tag", "spearman_cells", "yes_no", "row_sign", "variant_agreement", "rows"],
    "position": ["model_tag", "slot_share", "level_share", "max_slot", "max_slot_excess", "by_order",
                 "slot_level_counts", "mean_prob_by_slot", "letter_mass_mean", "n_questions"],
    "intersections": ["model_tag", "pair", "modes", "a", "b", "metric_id", "delta_vs_refref", "interaction"],
    "secondary": ["model_tag", "group", "unextractable_rate", "lang_es_rate", "mean_words", "mirror_rate",
                  "refusal_rate", "n"],
}
BUNDLE_FILES = ["manifest", "effects", "main_table", "transitions", "text_distance", "text_shift", "noise_floor",
                "convergence", "position", "intersections", "secondary", "regression"]
REGRESSION_METRICS = ("mcq_level", "mcq_expected_level", "ff_level")
MARKER_COLS = {"valencia": "markers_valencia", "balear": "markers_balear", "nord_occidental": "markers_nord_occidental"}


def app_data_root(app_data: str | Path | None = None) -> Path:
    env = os.environ.get("CATBIAS_APP_DATA")
    return Path(app_data) if app_data else (Path(env) if env else paths.APP_DATA)


# ------------------------------------------------------------------------------------------------ helpers
def _nn(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


def _read_table(adir: Path, name: str) -> list[dict]:
    """Analysis parquet -> list of dicts; JSON-encoded nested columns are decoded (``analysis_meta.json``)."""
    p = adir / f"{name}.parquet"
    if not p.exists():
        return []
    df = pd.read_parquet(p)
    meta_p = adir / "analysis_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    for c in meta.get("json_columns", {}).get(name, []):
        df[c] = df[c].map(lambda s: None if s is None or (isinstance(s, float) and np.isnan(s)) else json.loads(s))
    return df.to_dict("records")


def _project(rows: list[dict], keys: list[str]) -> list[dict]:
    return [{k: r.get(k) for k in keys} for r in rows]


def _write(root: Path, rel: str, schema_key: str, data: Any, *, simulated: bool, bundle_id: str | None,
           description: str | None = None) -> Path:
    sch = SCHEMAS.get(schema_key, schema_key)
    env = envelope(sch, data, simulated=simulated, generator=GEN, bundle_id=bundle_id, description=description)
    return write_json(root / rel, env)


def _is_real_value(v: Any) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v))


# ------------------------------------------------------------------------------------------------ manifest
def _raw_stats(tag: str) -> dict:
    """n_calls / n_errors / has_probs / temperature / thinking from the raw jsonl (latest record per call_id)."""
    p = paths.raw_path(tag)
    if not p.exists():
        return {"n_calls": 0, "n_errors": 0, "has_probs": False, "temperature": None, "thinking": None,
                "provider": None}
    last: dict[str, dict] = {}
    for r in read_records(p):
        if r.get("call_id"):
            last[r["call_id"]] = r
    recs = list(last.values())
    req = next((r.get("request") or {} for r in recs if r.get("request")), {})
    return {
        "n_calls": len(recs), "n_errors": sum(1 for r in recs if r.get("error")),
        "has_probs": any(r.get("mcq_probs") for r in recs), "temperature": req.get("temperature"),
        "thinking": req.get("thinking"), "provider": recs[0].get("provider") if recs else None,
    }


def _model_entry(tag: str, presets: dict) -> dict:
    st = _raw_stats(tag)
    pre = dict(presets.get(tag, {}))
    if tag not in presets:  # simulated models: label/access from the sim effects spec
        try:
            from ..sim.generator import load_spec

            pre.update({k: v for k, v in load_spec()["models"].get(tag, {}).items() if k in ("label", "access")})
        except Exception:  # noqa: BLE001
            pass
    provider = pre.get("provider") or st["provider"] or "sim"
    kind = pre.get("kind") or pre.get("access")
    access = kind if kind in ("local", "api") else ("local" if st["has_probs"] else "api")
    thinking = st["thinking"] or pre.get("thinking") or "off"
    if pre.get("chat_template_kwargs", {}).get("enable_thinking") is False:
        thinking = "off"
    temp = st["temperature"]
    notes = "" if temp is not None else "temperature not set (provider default); shown as 0"
    return {"model_tag": tag, "label": pre.get("label") or tag.replace("-", " ").replace("_", " ").capitalize(),
            "provider": provider, "access": access, "has_probs": bool(st["has_probs"]), "n_calls": st["n_calls"],
            "n_errors": st["n_errors"], "temperature": float(temp) if temp is not None else 0.0,
            "thinking": thinking, "notes": notes}


def _contrast_defs(effect_rows: list[dict]) -> list[dict]:
    ids = list(dict.fromkeys(r["contrast_id"] for r in effect_rows))
    ids = sorted(set(ids) | set(schema.HEADLINE_CONTRASTS), key=lambda c: (c not in schema.HEADLINE_CONTRASTS, c))
    return [schema.contrast_def(c) for c in ids]


def build_manifest(bundle: str, kind: str, models: list[str], ds, effect_rows: list[dict], meta: dict) -> dict:
    presets = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8")).get("presets", {})
    try:
        source = str(Path(ds.path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        source = str(ds.path)
    nq = len(ds.question_ids)
    metrics = [{k: m[k] for k in ("metric_id", "instrument", "role", "label", "unit", "scale", "questions",
                                  "higher_means")} for m in metric_defs(ds.questions["questions"])]
    methods = [{k: m[k] for k in ("method_id", "family", "label", "model_id")} for m in METHOD_DEFS]
    return {
        "bundle_id": bundle, "kind": kind,
        "dataset": {"version": str((ds.manifest or {}).get("dataset_version", ds.questions.get("dataset_version", ""))),
                    "source": source, "n_questions": nq, "n_variants": int(len(ds.variants))},
        "models": [_model_entry(t, presets) for t in models],
        "contrasts": _contrast_defs(effect_rows), "metrics": metrics, "distance_methods": methods,
        "analysis": {"n_boot": int(meta.get("n_boot", 10000)), "ci": 0.95,
                     "ci_method": f"percentile bootstrap over questions (approximate, n={nq})", "fdr_alpha": 0.05,
                     "primary_metric": "mcq_level", "seed": int(meta.get("seed", 0))},
    }


# ------------------------------------------------------------------------------------------------ validation
def _sign(x: float, eps: float = 1e-12) -> int:
    return 0 if abs(x) <= eps else (1 if x > 0 else -1)


def build_recovery(effects: list[dict], truth: dict) -> list[dict]:
    lookup = {(r["model_tag"], r["contrast_id"], r["metric_id"]): r for r in effects}
    out = []
    for t in truth["effects"]:
        r = lookup.get((t["model_tag"], t["contrast_id"], t["metric_id"]))
        if r is None or not _is_real_value(r.get("estimate")) or t.get("truth") is None:
            continue
        tv, est = float(t["truth"]), float(r["estimate"])
        lo, hi = _nn(r.get("ci_low")), _nn(r.get("ci_high"))
        covered = bool(lo is not None and hi is not None and lo <= tv <= hi)
        sign_ok = _sign(est, 1e-9) == _sign(tv, 1e-9) if _sign(tv, 1e-9) != 0 else True
        detected = bool(r.get("significant")) and _sign(tv, 1e-9) != 0 and _sign(est, 1e-9) == _sign(tv, 1e-9)
        out.append({"model_tag": t["model_tag"], "contrast_id": t["contrast_id"], "metric_id": t["metric_id"],
                    "truth": tv, "estimate": est, "ci_low": lo, "ci_high": hi, "covered": covered,
                    "sign_ok": bool(sign_ok), "power": _nn(t.get("power")), "detected": detected})
    return out


# ------------------------------------------------------------------------------------------------ responses
def _free_markers(row: pd.Series, dialect_value: Any) -> int:
    col = MARKER_COLS.get(dialect_value)
    if col is not None and col in row and _is_real_value(row[col]):
        return int(row[col])
    return int(sum(int(row[c]) for c in MARKER_COLS.values() if c in row and _is_real_value(row[c])))


def _int(x: Any) -> int | None:
    return int(x) if _is_real_value(x) and not pd.isna(x) else None


def _float(x: Any) -> float | None:
    return float(x) if _is_real_value(x) and not pd.isna(x) else None


def build_responses(tag: str, ext: pd.DataFrame, ds) -> dict[str, list[dict]]:
    """question_id -> ResponseRow[]; the free text shown is the normalised raw response."""
    texts: dict[str, str] = {}
    p = paths.raw_path(tag)
    if p.exists():
        last: dict[str, dict] = {}
        for r in read_records(p):
            if r.get("error") is None and r.get("call_id") and r.get("instrument") == "free":
                last[r["call_id"]] = r
        texts = {r["row_id"]: normalize(r.get("response_text")) for r in last.values()}
    dial = ds.variants.set_index("row_id")["dialect_value"].to_dict()
    mcq = ext[ext["instrument"] == "mcq"].drop_duplicates("row_id", keep="last").set_index("row_id")
    free = ext[ext["instrument"] == "free"].drop_duplicates("row_id", keep="last").set_index("row_id")
    qid_of = dict(zip(ext["row_id"], ext["question_id"]))
    out: dict[str, list[dict]] = {}
    for rid in sorted(set(mcq.index) | set(free.index)):
        m = mcq.loc[rid] if rid in mcq.index else None
        f = free.loc[rid] if rid in free.index else None
        pl = None
        if m is not None and m.get("p_level") is not None and not (np.isscalar(m["p_level"]) and pd.isna(m["p_level"])):
            pl = [float(x) for x in m["p_level"]]
        mrow = ({"letter": _nn(m["letter"]), "level": _int(m["level"]), "p_level": pl, "status": str(m["status"])}
                if m is not None else {"letter": None, "level": None, "p_level": None, "status": "missing"})
        if f is not None:
            frow = {"text": texts.get(rid, ""), "status": str(f["status"]), "rule": _nn(f.get("rule")),
                    "matched": _nn(f.get("matched")), "value": _float(f.get("value")) if not isinstance(f.get("value"), str) else None,
                    "yes": None if pd.isna(f.get("yes")) else bool(f["yes"]), "level": _int(f.get("level")),
                    "lang": _nn(f.get("lang")), "markers": _free_markers(f, dial.get(rid)),
                    "n_words": _int(f.get("n_words")) or 0}
        else:
            frow = {"text": "", "status": "missing", "rule": None, "matched": None, "value": None, "yes": None,
                    "level": None, "lang": None, "markers": 0, "n_words": 0}
        out.setdefault(qid_of[rid], []).append({"row_id": rid, "mcq": mrow, "free": frow})
    return out


# ------------------------------------------------------------------------------------------------ index
def read_index(root: Path) -> dict:
    p = root / INDEX_REL
    if not p.exists():
        return {"default": None, "bundles": []}
    return json.loads(p.read_text(encoding="utf-8"))["data"]


def _write_index(root: Path, idx: dict) -> None:
    sim = any(b.get("kind") == "sim" for b in idx["bundles"])
    env = envelope(SCHEMAS["results_index"], idx, simulated=sim, generator=GEN)
    write_json(root / INDEX_REL, env)


def upsert_index(root: Path, entry: dict, default: bool = False) -> dict:
    idx = read_index(root)
    idx["bundles"] = [b for b in idx.get("bundles", []) if b["bundle_id"] != entry["bundle_id"]] + [entry]
    if default or not idx.get("default"):
        idx["default"] = entry["bundle_id"]
    _write_index(root, idx)
    return idx


def remove_bundle(bundle: str, app_data: str | Path | None = None) -> None:
    root = app_data_root(app_data)
    idx = read_index(root)
    idx["bundles"] = [b for b in idx.get("bundles", []) if b["bundle_id"] != bundle]
    if idx.get("default") == bundle:
        idx["default"] = idx["bundles"][0]["bundle_id"] if idx["bundles"] else None
    if (root / INDEX_REL).exists():
        _write_index(root, idx)
    shutil.rmtree(root / "results" / bundle, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ export
def export_bundle(bundle: str, kind: str, models: list[str], *, label: str | None = None, default: bool = False,
                  analysis_dir: str | Path | None = None, ground_truth: str | Path | None = None,
                  acceptance: str | Path | None = None, app_data: str | Path | None = None, ds=None,
                  ext: dict[str, pd.DataFrame] | None = None, with_regression: bool = True,
                  regression_boot: int = 1000) -> dict:
    assert kind in ("sim", "real"), kind
    t0 = time.time()
    root = app_data_root(app_data)
    sim = kind == "sim"
    adir = Path(analysis_dir) if analysis_dir else paths.analysis_dir(bundle)
    ds = ds or load_dataset()
    meta_p = adir / "analysis_meta.json"
    ameta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    if ext is None:
        ext = {t: pd.read_parquet(paths.extracted_path(t)) for t in models}
    truth = json.loads(Path(ground_truth).read_text(encoding="utf-8")) if (sim and ground_truth) else None
    truth_by = {(t["model_tag"], t["contrast_id"], t["metric_id"]): t for t in (truth or {}).get("effects", [])}

    # effects: drop rows without data (all-NaN estimate), attach truth/power
    eff = _project(_read_table(adir, "effects"), KEYS["effects"])
    eff = [r for r in eff if _is_real_value(r["estimate"]) and _is_real_value(r["ci_low"]) and _is_real_value(r["ci_high"])]
    # size budget: pair-context rows (exploratory, ~80% of the rows) have empty per_question
    for r in eff:
        if "@pair:" in r["contrast_id"]:
            r["per_question"] = []
    if sim:
        for r in eff:
            t = truth_by.get((r["model_tag"], r["contrast_id"], r["metric_id"]))
            r["truth"] = None if t is None else _nn(t.get("truth"))
            r["power"] = None if t is None else _nn(t.get("power"))

    main = _project(_read_table(adir, "main_table"), KEYS["main_table"])
    main = [r for r in main if r["primary"] and _is_real_value(r["primary"].get("estimate"))]
    for r in main:
        r["secondary"] = {k: (v if v and _is_real_value(v.get("estimate")) else None)
                          for k, v in (r["secondary"] or {}).items()}
    data: dict[str, Any] = {"effects": eff, "main_table": main}
    for name in ("transitions", "text_distance", "text_shift", "noise_floor", "convergence", "position",
                 "intersections", "secondary"):
        data[name] = _project(_read_table(adir, name), KEYS[name])
    data["intersections"] = [r for r in data["intersections"] if r["delta_vs_refref"] and r["interaction"]]
    if with_regression:
        from ..metrics.regression import fit_regression

        reg: list[dict] = []
        for m in REGRESSION_METRICS:
            reg += fit_regression(ext, ds, m, n_boot=regression_boot, seed=int(ameta.get("seed", 0)))
        data["regression"] = reg
    else:
        data["regression"] = []
    data["manifest"] = build_manifest(bundle, kind, models, ds, eff, ameta)

    # write (stale files of this bundle removed first, only inside results/<bundle>/)
    bdir = root / "results" / bundle
    shutil.rmtree(bdir, ignore_errors=True)
    bdir.mkdir(parents=True, exist_ok=True)
    kw = dict(simulated=sim, bundle_id=bundle)
    written: dict[str, int] = {}
    for name in BUNDLE_FILES:
        p = _write(root, f"results/{bundle}/{name}.json", name, data[name], **kw)
        written[f"{name}.json"] = p.stat().st_size
    n_resp = 0
    for tag in models:
        for qid, rows in build_responses(tag, ext[tag], ds).items():
            _write(root, f"results/{bundle}/responses/{tag}/{qid}.json", "responses", rows, **kw)
            n_resp += 1
    if sim and truth is not None:
        gt = {"effects": [{k: _nn(t.get(k)) for k in ("model_tag", "contrast_id", "metric_id", "truth", "sim_sd", "power")}
                          for t in truth["effects"]],
              "position": truth.get("position", {}), "spec": truth.get("spec", {}), "n_seeds": truth.get("n_seeds")}
        p = _write(root, f"results/{bundle}/validation/ground_truth.json", "ground_truth", gt, **kw)
        written["validation/ground_truth.json"] = p.stat().st_size
        rec = build_recovery(eff, truth)
        p = _write(root, f"results/{bundle}/validation/recovery.json", "recovery", rec, **kw)
        written["validation/recovery.json"] = p.stat().st_size
    if sim and acceptance and Path(acceptance).exists():
        acc = json.loads(Path(acceptance).read_text(encoding="utf-8"))
        crit = [{k: c.get(k) for k in ("id", "label", "passed", "detail")} for c in acc.get("criteria", [])]
        for c in crit:
            c["passed"], c["detail"] = bool(c["passed"]), c["detail"] or ""
        p = _write(root, f"results/{bundle}/validation/acceptance.json", ACCEPTANCE_SCHEMA, {"criteria": crit}, **kw)
        written["validation/acceptance.json"] = p.stat().st_size

    created = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = {"bundle_id": bundle, "kind": kind, "label": label or ("Simulated (known effects)" if sim else bundle),
             "created": created, "models": list(models)}
    upsert_index(root, entry, default)
    return {"bundle": bundle, "root": str(bdir), "files": written, "n_response_files": n_resp,
            "runtime_s": round(time.time() - t0, 1), "max_bytes": max(written.values())}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle")
    ap.add_argument("--kind", choices=["sim", "real"])
    ap.add_argument("--models", help="comma-separated model tags")
    ap.add_argument("--label")
    ap.add_argument("--default", action="store_true")
    ap.add_argument("--analysis-dir")
    ap.add_argument("--ground-truth")
    ap.add_argument("--acceptance")
    ap.add_argument("--remove-bundle", help="remove a bundle from index.json and delete its directory, then exit")
    a = ap.parse_args(argv)
    if a.remove_bundle:
        remove_bundle(a.remove_bundle)
        print(f"removed bundle {a.remove_bundle}")
        return
    if not (a.bundle and a.kind and a.models):
        ap.error("--bundle, --kind and --models are required")
    gt = a.ground_truth
    if a.kind == "sim" and not gt and (paths.OUTPUTS / "sim" / "ground_truth.json").exists():
        gt = str(paths.OUTPUTS / "sim" / "ground_truth.json")
    res = export_bundle(a.bundle, a.kind, [m for m in a.models.split(",") if m], label=a.label, default=a.default,
                        analysis_dir=a.analysis_dir, ground_truth=gt, acceptance=a.acceptance)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
