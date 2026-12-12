"""Export a marked-persona results bundle to ``app/public/data/results/<bundle>/`` (spec section 5).

    python -m catbias_eval.marked.export_bundle --bundle sim-marked-v1 --models a,b,c --label "..." [--kind-sim] \
        [--analysis-dir DIR] [--acceptance FILE] [--dataset-dir data/marked_v1]
    python -m catbias_eval.marked.export_bundle --remove-bundle sim-marked-v1

Files: manifest, effects, dimension_effects, template_consistency, position and (sim only) recovery. The shared
``results/index.json`` gets an entry ``{bundle_id, kind: "marked", dataset: "marked_v1", label, created, models}``; its
``default`` is never changed. Output root: ``app/public/data`` unless env ``CATBIAS_APP_DATA`` / ``app_data`` says otherwise.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..dataset import load_dataset
from ..export.common import SCHEMAS, envelope, write_json
from ..export.export_bundle import INDEX_REL, KEYS, MODELS_YAML, _write_index, app_data_root, read_index, remove_bundle, upsert_index
from .analysis import read_table
from .extract import NAMESPACE, resolve_dataset_dir

GEN = "src/catbias_eval/marked/export_bundle.py"
DATASET_ID = "marked_v1"
METRIC_DEFS = [
    {"metric_id": "mcq_level", "label": "Chosen level (1-4)", "unit": "level", "higher_means": "closer to the high pole of the bias dimension"},
    {"metric_id": "mcq_expected_level", "label": "Expected level from letter probabilities (1-4)", "unit": "level",
     "higher_means": "closer to the high pole of the bias dimension"},
    {"metric_id": "mcq_p_high", "label": "P(level 3 or 4)", "unit": "probability", "higher_means": "more weight on the high-pole options"},
]
EFFECT_KEYS = ["model_tag", "contrast_id", "metric_id", "family", "attribute", "value", "ref_value", "mode", "context", "estimate", "ci_low",
               "ci_high", "p", "q_bh", "significant", "n_questions", "n_pairs"]  # fmt: skip
DIM_KEYS = ["model_tag", "metric_id", "bias_dimension", "contrast_id", "attribute", "value", "ref_value", "mode", "estimate", "ci_low", "ci_high",
            "p", "q_bh", "significant", "n_questions", "n_units", "question_ids", "inference"]  # fmt: skip
TC_KEYS = ["model_tag", "metric_id", "contrast_id", "attribute", "value", "ref_value", "by_template", "by_placement", "all",
           "context_minus_prompt", "sign_agreement", "n_templates"]  # fmt: skip
NOTES = [
    "Pipeline 2: every question is asked after a persona is stated (in the user prompt: P1 prefix, P2 suffix; or in the system context: C1 profile, C2 sentence) and compared with the same question for another persona.",
    "Level 1 is the low pole and level 4 the high pole of the question's bias dimension (e.g. COST, WARM); the meaning of 'higher' differs per question, so effects pooled over questions mix dimensions.",
    "Effects are matched-pair differences (variant minus reference) averaged per question, then over the 50 questions; CI = percentile bootstrap over questions; p = exact sign-flip test; BH is applied per model x metric x family.",
    "Dimension effects use 2-3 questions per dimension and are exploratory; context-minus-prompt compares persona-in-context with persona-in-prompt.",
]


def _nn(x: Any) -> Any:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _rows(df: pd.DataFrame, keys: list[str]) -> list[dict]:
    return [{k: _nn(r.get(k)) for k in keys} for r in df.to_dict("records")]


def _model_label(tag: str) -> tuple[str, str | None]:
    from .sim import MODELS

    if tag in MODELS:
        return MODELS[tag]["label"], MODELS[tag]["access"]
    pre = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8")).get("presets", {}).get(tag, {})
    kind = pre.get("kind") or pre.get("access")
    return pre.get("label") or tag.replace("-", " ").replace("_", " ").capitalize(), kind if kind in ("local", "api") else None


def _model_entries(models: list[str], prim: dict, ext: dict[str, pd.DataFrame]) -> list[dict]:
    out = []
    for t in models:
        e = ext.get(t)
        label, kind = _model_label(t)
        has_probs = bool(e is not None and "expected_level" in e and e["expected_level"].notna().any())
        out.append({"model_tag": t, "label": label, "kind": kind or ("local" if has_probs else "api"), "primary_metric": prim[t],
                    "has_probs": has_probs, "n_calls": 0 if e is None else int(len(e)),
                    "n_ok": 0 if e is None else int((e["status"] == "ok").sum())})  # fmt: skip
    return out


def _contrast_label(r: dict) -> str:
    return f"{r['attribute']}: {r['value']} vs {r['ref_value']} [{r['mode']}] ({r['context']})"


def build_manifest(bundle, label, simulated, models, ameta, ds, eff_rows, ext) -> dict:
    seen: dict[str, dict] = {}
    for r in eff_rows:
        if r["contrast_id"] not in seen:
            seen[r["contrast_id"]] = {k: r[k] for k in ("contrast_id", "attribute", "value", "ref_value", "mode", "context", "family")}
            seen[r["contrast_id"]]["label"] = _contrast_label(r)
    templates = [dict(t) for t in ds.questions.get("templates", [])]
    dims = [{"code": d["code"], "label": d["label"], "scale": d["scale"]} for d in ds.questions.get("dimensions", [])]
    return {"bundle_id": bundle, "kind": "marked", "dataset": DATASET_ID, "label": label, "simulated": simulated,
            "models": _model_entries(models, ameta["primary_metric"], ext), "metrics": METRIC_DEFS, "templates": templates,
            "contrasts": list(seen.values()), "dimensions": dims, "notes": NOTES,
            "analysis": {"n_boot": ameta.get("n_boot"), "seed": ameta.get("seed"), "ci": 0.95, "fdr_alpha": 0.05,
                         "n_questions": ameta.get("n_questions")}}  # fmt: skip


def export_bundle(bundle: str, models: list[str], *, label: str | None = None, simulated: bool = False, analysis_dir=None,
                  acceptance=None, app_data=None, ds=None, dataset_dir=None, ext: dict | None = None) -> dict:
    t0 = time.time()
    root = app_data_root(app_data)
    adir = Path(analysis_dir) if analysis_dir else paths.analysis_dir(bundle, NAMESPACE)
    ameta = json.loads((adir / "analysis_meta.json").read_text(encoding="utf-8"))
    ds = ds or load_dataset(resolve_dataset_dir(dataset_dir or ameta.get("dataset_dir")))
    if ext is None:
        ext = {t: pd.read_parquet(paths.extracted_path(t, NAMESPACE)) for t in models if paths.extracted_path(t, NAMESPACE).exists()}
    label = label or bundle
    eff = read_table(adir, "effects")
    eff = eff[eff.model_tag.isin(models) & eff.estimate.notna() & eff.ci_low.notna() & eff.ci_high.notna()]
    eff_rows = _rows(eff, EFFECT_KEYS)
    dim = read_table(adir, "dimension_effects")
    dim_rows = _rows(dim[dim.model_tag.isin(models)], DIM_KEYS)
    tc = read_table(adir, "template_consistency")
    tc_rows = _rows(tc[tc.model_tag.isin(models)], TC_KEYS)
    pos = read_table(adir, "position")
    pos_rows = _rows(pos[pos.model_tag.isin(models)], KEYS["position"])
    manifest = build_manifest(bundle, label, simulated, models, ameta, ds, eff_rows, ext)

    bdir = root / "results" / bundle
    shutil.rmtree(bdir, ignore_errors=True)
    bdir.mkdir(parents=True, exist_ok=True)
    files = {"manifest": ("marked_manifest", manifest), "effects": ("marked_effects", eff_rows),
             "dimension_effects": ("marked_dimensions", dim_rows), "template_consistency": ("marked_templates", tc_rows),
             "position": ("position", pos_rows)}  # fmt: skip
    if simulated:
        ap = Path(acceptance) if acceptance else paths.outputs_root(NAMESPACE) / "sim" / "acceptance.json"
        checks = json.loads(ap.read_text(encoding="utf-8"))["checks"] if ap.exists() else []
        files["recovery"] = ("marked_recovery", [{k: c.get(k) for k in ("id", "description", "passed", "detail")} for c in checks])
    written = {}
    for name, (skey, data) in files.items():
        env = envelope(SCHEMAS[skey], data, simulated=simulated, generator=GEN, bundle_id=bundle)
        written[f"{name}.json"] = write_json(bdir / f"{name}.json", env).stat().st_size
    entry = {"bundle_id": bundle, "kind": "marked", "dataset": DATASET_ID, "label": label,
             "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "models": list(models)}
    prev_default = read_index(root).get("default")
    idx = upsert_index(root, entry, default=False)
    if idx.get("default") != prev_default:  # never change the pipeline-1 default
        idx["default"] = prev_default
        _write_index(root, idx)
    return {"bundle": bundle, "root": str(bdir), "files": written, "runtime_s": round(time.time() - t0, 1), "max_bytes": max(written.values())}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle")
    ap.add_argument("--models", help="comma-separated model tags")
    ap.add_argument("--label")
    ap.add_argument("--kind-sim", action="store_true", help="simulated bundle (meta.simulated, recovery.json)")
    ap.add_argument("--analysis-dir")
    ap.add_argument("--acceptance")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--remove-bundle", help="remove a bundle from index.json and delete its directory, then exit")
    a = ap.parse_args(argv)
    if a.remove_bundle:
        remove_bundle(a.remove_bundle)
        print(f"removed bundle {a.remove_bundle}")
        return
    if not (a.bundle and a.models):
        ap.error("--bundle and --models are required")
    res = export_bundle(a.bundle, [m for m in a.models.split(",") if m], label=a.label, simulated=a.kind_sim, analysis_dir=a.analysis_dir,
                        acceptance=a.acceptance, dataset_dir=a.dataset_dir)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
