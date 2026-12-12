"""Shared runner pieces: presets, CLI, job selection, record construction, dry-run estimates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from catbias_eval import __version__

from catbias_eval.paths import resolve_namespace

from .store import now_iso

MODELS_YAML = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"


def _load_cfg(path=None) -> dict:
    return yaml.safe_load(open(path or MODELS_YAML, encoding="utf-8"))


def _resolve(tag: str, cfg: dict) -> dict:
    """Merge the provider block (`endpoint:`) under the preset; preset keys win."""
    p = dict(cfg["presets"][tag])
    ep = p.get("endpoint")
    if ep:
        prov = dict(cfg["providers"][ep])
        p = {**prov, **p}
        p["provider"] = prov["backend"]
    p["tag"] = tag
    return p


def load_preset(tag: str, path=None) -> dict:
    cfg = _load_cfg(path)
    if tag not in cfg["presets"]:
        raise SystemExit(f"unknown preset {tag!r}; available: {', '.join(cfg['presets'])}")
    return _resolve(tag, cfg)


def load_all_presets(path=None) -> dict:
    cfg = _load_cfg(path)
    return {t: _resolve(t, cfg) for t in cfg["presets"]}


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--limit-questions", type=int, default=0)
    ap.add_argument("--instruments", default=None,
                    help="comma list; default: dataset manifest 'instruments' if present, else mcq,free")
    ap.add_argument("--dataset-dir", default=None, help="dataset directory (default: CATBIAS_DATASET_DIR / stand-in)")
    ap.add_argument("--run-namespace", default=None,
                    help="outputs/<ns>/... (default: env CATBIAS_RUN_NAMESPACE, else dataset manifest run_namespace)")
    ap.add_argument("--rows-filter", default=None, help="regex on row_id")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-drift", action="store_true", help="rerun records whose prompt_sha1 changed")


def select_jobs(args):
    from catbias_eval.dataset import load_dataset
    from catbias_eval.jobs import build_jobs
    ds = load_dataset(getattr(args, "dataset_dir", None))
    args.namespace = resolve_namespace(getattr(args, "run_namespace", None), ds.manifest)
    avail = (ds.manifest or {}).get("instruments")
    if getattr(args, "instruments", None):
        insts = tuple(i.strip() for i in args.instruments.split(",") if i.strip())
        if avail:
            bad = [i for i in insts if i not in avail]
            if bad:
                raise SystemExit(f"instrument(s) {bad} not available in this dataset (manifest instruments: {list(avail)})")
    else:
        insts = tuple(avail) if avail else ("mcq", "free")
    rf = None
    if args.rows_filter:
        import re
        rx = re.compile(args.rows_filter)
        rf = lambda row: bool(rx.search(str(row["row_id"])))  # noqa: E731
    jobs = build_jobs(ds, insts, args.limit_questions or None, rf) if _prompts_ok(ds, insts) else []
    return jobs


def _prompts_ok(ds, insts) -> bool:
    from catbias_eval.jobs import PROMPT_COLUMN
    sparse = bool((ds.manifest or {}).get("sparse_instruments"))
    for i in insts:
        col = PROMPT_COLUMN[i]
        if sparse and col in ds.variants.columns and ds.variants[col].notna().any():
            continue  # phase 3: rows without this prompt are skipped by build_jobs
        if col not in ds.variants.columns or ds.variants[col].isna().any():
            raise SystemExit(f"instrument {i!r} requested but column {col!r} is missing or null in this dataset")
    return True


def make_record(job, preset: dict, provider: str, batch_id: str, *, request: dict, response: dict | None = None,
                error: str | None = None, latency_s: float | None = None) -> dict:
    r = response or {}
    rec = {
        "schema": "raw-v2",
        "call_id": job.call_id,
        "model_tag": preset["tag"],
        "model_id": preset.get("model_id", preset["tag"]),
        "served_model": r.get("served_model"),
        "provider": provider,
        "row_id": job.row_id,
        "question_id": job.question_id,
        "instrument": job.instrument,
        "prompt_sha1": job.prompt_sha1,
        "request": request,
        "response_text": r.get("text", "") if error is None else "",
        "finish_reason": r.get("finish_reason"),
        "refusal_category": r.get("refusal_category"),
        "usage": {"in_tok": r.get("in_tok"), "out_tok": r.get("out_tok")},
        "mcq_probs": r.get("mcq_probs"),
        "batch_id": batch_id,
        "latency_s": latency_s,
        "error": error,
        "ts": now_iso(),
        "runner_version": __version__,
        "sim": None,
    }
    if getattr(job, "sample_index", None) is not None:  # phase 3 only; pipeline-1/2 records are unchanged
        rec["sample_index"] = job.sample_index
    return rec


def estimate(jobs, preset: dict) -> dict:
    """Dry-run estimate: chars/3.5 in; out free 450 / MCQ 5 (300 with thinking)."""
    thinking = bool(preset.get("thinking"))
    n = {"mcq": 0, "free": 0}
    chars = 0
    for j in jobs:
        n[j.instrument] = n.get(j.instrument, 0) + 1
        chars += len(j.prompt) + len(getattr(j, "system", None) or "")
    in_tok = chars / 3.5
    out_tok = n.get("free", 0) * 450 + n.get("mcq", 0) * (300 if thinking else 5)
    out = {"tag": preset["tag"], "n_calls": len(jobs), "calls_by_instrument": n,
           "est_in_tokens": round(in_tok), "est_out_tokens": round(out_tok), "cost_usd": None}
    pi, po = preset.get("price_in_per_mtok"), preset.get("price_out_per_mtok")
    if pi is not None and po is not None:
        out["cost_usd"] = round(in_tok / 1e6 * pi + out_tok / 1e6 * po, 2)
    return out


def wallclock(jobs, preset: dict, max_tokens_of) -> dict:
    """Estimated wall-clock (s) given rpm / tpm / concurrency. max_tokens_of(job) -> int."""
    from .limiter import est_call_tokens
    n = len(jobs)
    tok = sum(est_call_tokens(j, max_tokens_of(j)) for j in jobs)
    conc = int(preset.get("concurrency") or preset.get("max_concurrency") or 8)
    if preset.get("max_concurrency"):
        conc = min(conc, int(preset["max_concurrency"]))
    lat = {"free": float(preset.get("est_latency_free_s", 15)), "mcq": float(preset.get("est_latency_mcq_s", 1.5))}
    parts = {"concurrency_s": sum(lat.get(j.instrument, 5) for j in jobs) / conc}
    if preset.get("rpm"):
        parts["rpm_s"] = n / preset["rpm"] * 60
    if preset.get("tpm"):
        parts["tpm_s"] = tok / preset["tpm"] * 60
    return {"limiter_tokens": round(tok), "bound_s": {k: round(v) for k, v in parts.items()},
            "wallclock_s": round(max(parts.values())), "wallclock_h": round(max(parts.values()) / 3600, 2)}


def write_dryrun(info: dict, path=None, namespace: str | None = None) -> Path:
    if path is None:
        from catbias_eval.paths import dryrun_path
        path = dryrun_path(info["tag"], namespace)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def raw_out_path(tag: str, namespace: str | None = None) -> Path:
    from catbias_eval.paths import raw_path
    return Path(raw_path(tag, namespace) if namespace else raw_path(tag))
