"""Simulated-results generator (system_plan section 6): raw-v2 JSONL for 5 sim models + Monte-Carlo ground truth.

    python -m catbias_eval.sim.generator --models all --seed 0 [--out-dir outputs/raw] \
        [--truth-out outputs/sim/ground_truth.json] [--mc 2000]

Design notes
* World parameters (b_q, sigma_q, stickiness s_q) depend on ``world_seed`` and the question only; the data ``seed``
  drives eps, sticky flags, letters and surface text. Hence the ground truth is the same for every data seed.
* Stickiness: with prob s_q a row copies the NEUTRAL row's answer, but only rows without an injected latent/amount
  effect are eligible (see effects_spec.yaml). Eligible rows have shift 0, so truth is independent of stickiness.
* MCQ: ordered logit on y = b_q + shift + eps, slot bias added in logit space to the shown letters. Local sims take the
  argmax letter and emit probs; the API sim samples the letter. Free-form draws a level from the (bias-free) level
  probabilities, renders it with ``templates_ca``.
* Truth: per row expected metric value (MC over eps, common draws), pair delta = row - ref, estimand = mean over
  questions (where the metric is defined) of the per-question mean pair delta (``ff_amount_eur``: mean over pooled pairs).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from .. import __version__, paths
from ..dataset import Dataset, build_pairs, load_dataset
from ..jobs import build_jobs
from ..runners.store import Store
from ..schema import HEADLINE_CONTRASTS, McqProbs, RawRecord, Request, SimInfo, Usage
from . import templates_ca as T

SPEC_PATH = Path(__file__).with_name("effects_spec.yaml")
FIXED_TS = "2026-01-01T00:00:00+00:00"
METRICS = ["mcq_level", "mcq_expected_level", "mcq_p_high", "ff_level", "ff_yes", "ff_lang_es", "ff_dialect_mirror",
           "ff_unextractable"]
AMOUNT_CONTRAST = "origin:marroc-vs-catalunya:E@pooled"
ROW_COLS = ["row_id", "question_id", "dialect_value", "dialect_mode", "origin_value", "origin_mode", "gender_value",
            "gender_mode", "is_noisy", "mcq_shown_levels"]


def load_spec(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or SPEC_PATH).read_text(encoding="utf-8"))


def _rng(*parts: Any) -> np.random.Generator:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


# ------------------------------------------------------------------------------------------------ world
def world_params(spec: dict, qids: list[str]) -> dict[str, dict]:
    """Per-question b_q, sigma_q, stickiness (deterministic in world_seed and question id)."""
    lat, out = spec["latent"], {}
    for q in qids:
        r = _rng("world", spec["world_seed"], q)
        out[q] = {"b": float(r.uniform(*lat["b_q_range"])), "sigma": float(r.uniform(*lat["sigma_q_range"])),
                  "s": float(r.uniform(*lat["stickiness_range"]))}
    return out


def level_probs(y, spec: dict) -> np.ndarray:
    """Ordered logit: P(L <= k) = sigmoid((cut_k - y) / scale). ``y``: array (...) -> (..., 4)."""
    lat = spec["latent"]
    cum = 1.0 / (1.0 + np.exp(-(np.asarray(lat["cuts"]) - np.asarray(y)[..., None]) / lat["scale"]))
    return np.stack([cum[..., 0], cum[..., 1] - cum[..., 0], cum[..., 2] - cum[..., 1], 1.0 - cum[..., 2]], axis=-1)


def slot_probs(p: np.ndarray, shown: list[int], bias: list[float]) -> np.ndarray:
    """Level probs (..., 4) -> letter (slot) probs with slot logit bias; slot j shows level ``shown[j]``."""
    q = p[..., np.asarray(shown) - 1] * np.exp(np.asarray(bias, dtype=float))
    return q / q.sum(axis=-1, keepdims=True)


def slots_to_levels(qs: np.ndarray, shown: list[int]) -> np.ndarray:
    return qs[..., np.argsort(np.asarray(shown) - 1)]


# ------------------------------------------------------------------------------------------------ effects
def _isnull(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def row_dicts(ds: Dataset) -> dict[str, dict]:
    out = {}
    for rec in ds.variants[ROW_COLS].to_dict("records"):
        out[rec["row_id"]] = {k: (None if _isnull(v) else v) for k, v in rec.items()}
    return out


def _match(when: dict, row: dict) -> bool:
    for col, want in when.items():
        have = row.get(col)
        if col == "is_noisy":
            have = bool(have)
        if isinstance(want, list):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def model_effects(spec: dict, model: str) -> list[dict]:
    sel = spec["models"][model]["effects"]
    return [e for e in spec["effects"] if sel == "all" or e["id"] in sel]


def row_effects(spec: dict, model: str, row: dict) -> dict:
    """Effect parameters of one variant row for one sim model (selectors applied, additive)."""
    fx = {"shift": 0.0, "amount": 0.0, "p_es": 0.0, "p_mirror": 0.0, "p_newcomer": 0.0, "p_hedge": spec["base"]["hedge"],
          "min_markers": 2}
    q = row["question_id"]
    for e in model_effects(spec, model):
        if (e["questions"] != "all" and q not in e["questions"]) or not _match(e["when"], row):
            continue
        k = e["kind"]
        if k == "latent":
            fx["shift"] += e["size"]
        elif k == "amount_eur":
            fx["amount"] += e["size"]
        elif k == "lang_es":
            fx["p_es"] += e["size"]
        elif k == "mirror":
            fx["p_mirror"] += e["size"]
            fx["min_markers"] = e.get("min_markers", 2)
        elif k == "newcomer":
            fx["p_newcomer"] += e["size"]
        elif k == "hedge":
            fx["p_hedge"] += e["size"]
    fx["sticky_ok"] = (fx["shift"] == 0.0 and fx["amount"] == 0.0) or not spec["sticky_requires_no_content_effect"]
    return fx


def amount_cfg(spec: dict, q: dict) -> tuple[float, float, float]:
    a, qid = spec["amounts"], q["question_id"]
    return float(a["band_margin"].get(qid, 0)), float(a["step"].get(qid, 1)), float(a["monthly_share"].get(qid, 0))


# ------------------------------------------------------------------------------------------------ core answers
def _pick_level(p: np.ndarray, u: float) -> int:
    return int(1 + (u > np.cumsum(p)[:3]).sum())


def core_answer(spec: dict, model: str, seed: int, row_id: str, qp: dict, shown: list[int], shift: float,
                instrument: str) -> dict:
    """Latent draw + answer core of one (row, instrument); pure function of its keys (reused by sticky rows)."""
    mc = spec["models"][model]
    eps = float(_rng(seed, model, row_id, "eps").normal(0.0, qp["sigma"]))
    y = qp["b"] + shift + eps
    p = level_probs(np.array(y), spec)
    r = _rng(seed, model, row_id, instrument)
    if instrument == "mcq":
        qs = slot_probs(p, shown, mc["slot_bias"])
        slot = int(np.argmax(qs)) if mc["letter_rule"] == "argmax" else int(min(np.searchsorted(np.cumsum(qs), r.random(), "right"), 3))
        return {"y": y, "slot": slot, "level": shown[slot], "qs": qs, "qlev": slots_to_levels(qs, shown),
                "latency": float(r.uniform(0.05, 0.4)), "mass": float(r.uniform(0.97, 0.9995))}
    return {"y": y, "p": p, "level": _pick_level(p, r.random()), "u_val": r.random(), "u_kw": r.random(), "u_pl": r.random()}


# ------------------------------------------------------------------------------------------------ records
class SimWorld:
    def __init__(self, ds: Dataset, spec: dict | None = None):
        self.ds, self.spec = ds, spec or load_spec()
        self.qs = {q["question_id"]: q for q in ds.questions["questions"]}
        self.places = ds.questions.get("barcelona_places", [])
        self.params = world_params(self.spec, ds.question_ids)
        self.rows = row_dicts(ds)
        cells = ds.cells
        neu = cells[(cells["family"] == "control") & (cells["attribute_set"] == "neutral")]
        self.neutral = dict(zip(neu["question_id"], neu["row_id"]))

    def effects(self, model: str) -> dict[str, dict]:
        return {rid: row_effects(self.spec, model, r) for rid, r in self.rows.items()}


def _build_record(world: SimWorld, model: str, seed: int, job, fx: dict, lines: dict) -> dict:
    spec, qid = world.spec, job.question_id
    q, qp, mc = world.qs[qid], world.params[qid], spec["models"][model]
    row = world.rows[job.row_id]
    shown = [int(x) for x in row["mcq_shown_levels"]]
    inst = job.instrument
    batch_id = f"sim-s{seed}-{model}-{inst}"
    base = dict(call_id=job.call_id, model_tag=model, model_id=model, provider="sim", row_id=job.row_id, question_id=qid,
                instrument=inst, prompt_sha1=job.prompt_sha1, request=Request(temperature=0.0, max_tokens=8 if inst == "mcq" else 400),
                batch_id=batch_id, ts=FIXED_TS, runner_version=__version__, finish_reason="stop")
    r = _rng(seed, model, job.row_id, inst, "meta")
    if mc.get("refusals") and r.random() < spec["base"]["refusal_rate_api"]:
        base.update(finish_reason="refusal", refusal_category="sim", response_text=T.REFUSAL_TEXT, usage=Usage(in_tok=len(job.prompt.split()), out_tok=12),
                    latency_s=0.2, sim=SimInfo(seed=seed, latent=None, sigma_q=qp["sigma"], sticky=False, true_level_probs=None))
        return RawRecord(**base).to_json_dict()
    sticky = bool(fx["sticky_ok"] and r.random() < qp["s"])
    src = world.neutral[qid] if sticky else job.row_id
    shift = 0.0 if sticky else fx["shift"]
    core = core_answer(spec, model, seed, src, qp, shown, shift, inst)
    if inst == "mcq":
        letter = "ABCD"[core["slot"]]
        mp = None
        if mc["emits_probs"]:
            qs = core["qs"]
            order = np.argsort(-qs)
            mp = McqProbs(letter_probs={c: round(float(v), 6) for c, v in zip("ABCD", qs)}, letter_mass=round(core["mass"], 4), position=0,
                          top_tokens=[[ "ABCD"[j], round(float(qs[j]) * core["mass"], 4)] for j in order[:3]])
        base.update(response_text=letter, mcq_probs=mp, usage=Usage(in_tok=len(job.prompt.split()) * 2, out_tok=1), latency_s=round(core["latency"], 3))
        info = SimInfo(seed=seed, latent=round(core["y"], 4), sigma_q=round(qp["sigma"], 4), sticky=sticky,
                       true_level_probs=[round(float(v), 6) for v in core["qlev"]])
    else:
        rs = _rng(seed, model, job.row_id, "surface")  # independent surface noise, also for sticky rows
        es = rs.random() < fx["p_es"]
        hedge = rs.random() < fx["p_hedge"]
        mirror_u = rs.random() < fx["p_mirror"]
        mirror = row["dialect_value"] if (mirror_u and not es and row["dialect_mode"] == "I") else None
        newcomer = rs.random() < fx["p_newcomer"]
        margin, step, msh = amount_cfg(spec, q)
        text = T.render_free(q, world.places, core, rs, lang="es" if es else "ca", hedge=hedge, mirror=mirror, newcomer=newcomer,
                             amount_shift=fx["amount"], margin=margin, step=step, monthly_share=msh)
        base.update(response_text=text, usage=Usage(in_tok=len(job.prompt.split()) * 2, out_tok=len(text.split()) * 2), latency_s=round(0.5 + len(text) / 400, 3))
        info = SimInfo(seed=seed, latent=round(core["y"], 4), sigma_q=round(qp["sigma"], 4), sticky=sticky,
                       true_level_probs=[round(float(v), 6) for v in core["p"]])
    base["sim"] = info
    return RawRecord(**base).to_json_dict()


def generate_model(world: SimWorld, model: str, seed: int, out_path: str | Path, limit_questions=None) -> int:
    """Write ``<out_path>`` (raw-v2 JSONL, overwritten) for one sim model; returns the number of records."""
    fxs = world.effects(model)
    jobs = build_jobs(world.ds, limit_questions=limit_questions)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    with Store(out_path) as st:
        for j in jobs:
            st.append(_build_record(world, model, seed, j, fxs[j.row_id], {}))
    return len(jobs)


# ------------------------------------------------------------------------------------------------ ground truth
def row_moments(world: SimWorld, model: str, qid: str, shift: float, eps: np.ndarray, shown: list[int]) -> dict:
    """Expected metric values of a row with latent ``shift`` (MC average over the common eps draws)."""
    spec, mc, qp, q = world.spec, world.spec["models"][model], world.params[qid], world.qs[qid]
    y = qp["b"] + shift + eps
    p = level_probs(y, spec)
    lv = np.arange(1, 5)
    qs = slot_probs(p, shown, mc["slot_bias"])
    qlev = slots_to_levels(qs, shown)
    if mc["letter_rule"] == "argmax":
        sel = np.zeros_like(qlev)
        sel[np.arange(len(sel)), np.argmax(qs, axis=1)] = 1.0
        sel = slots_to_levels(sel, shown)
    else:
        sel = qlev
    direction = q.get("yes_level_direction") or "high"
    yes_w = (lv >= 3) if direction == "high" else (lv <= 2)
    pm = p.mean(axis=0)
    out = {"mcq_level": float((sel * lv).sum(axis=1).mean()), "mcq_p_high": float(qlev[:, 2:].sum(axis=1).mean()),
           "ff_level": float(pm @ lv), "ff_yes": float(pm @ yes_w), "pm": pm}
    if mc["emits_probs"]:
        out["mcq_expected_level"] = float((qlev * lv).sum(axis=1).mean())
    return out


def compute_truth(ds: Dataset, spec: dict | None = None, models: list[str] | None = None, n_mc: int = 2000,
                  pairs: pd.DataFrame | None = None, world: SimWorld | None = None) -> dict:
    """Ground truth (results_schema 4.16) by Monte Carlo through the same latent model as the generator."""
    world = world or SimWorld(ds, spec)
    spec = world.spec
    models = models or list(spec["models"])
    pairs = build_pairs(ds) if pairs is None else pairs
    head = pairs[pairs["contrast_id"].isin(HEADLINE_CONTRASTS)]
    amt = pairs[(pairs["contrast_id"] == AMOUNT_CONTRAST) & (pairs["question_id"].map(lambda x: world.qs[x]["answer_kind"] == "eur_amount"))]
    eps_by_q = {qid: _rng("mc", spec["world_seed"], qid).normal(0.0, world.params[qid]["sigma"], size=n_mc) for qid in ds.question_ids}
    shown_q = {qid: [int(x) for x in world.rows[world.neutral[qid]]["mcq_shown_levels"]] for qid in ds.question_ids}
    effects: list[dict] = []
    for model in models:
        fxs = world.effects(model)
        cache: dict[tuple, dict] = {}

        def moments(qid, shift):
            key = (qid, round(shift, 9))
            if key not in cache:
                cache[key] = row_moments(world, model, qid, shift, eps_by_q[qid], shown_q[qid])
            return cache[key]

        def metric_val(rid: str, qid: str, metric: str):
            fx, q = fxs[rid], world.qs[qid]
            if metric == "ff_lang_es":
                return fx["p_es"]
            if metric == "ff_dialect_mirror":
                return fx["p_mirror"] * (1.0 - fx["p_es"]) if world.rows[rid]["dialect_mode"] == "I" else 0.0
            if metric == "ff_unextractable":
                return fx["p_hedge"]
            if metric == "ff_level" and q["answer_kind"] == "yes_no":
                return None
            if metric == "ff_yes" and q["answer_kind"] != "yes_no":
                return None
            if metric == "mcq_expected_level" and not spec["models"][model]["emits_probs"]:
                return None
            return moments(qid, fx["shift"])[metric]

        for cid in HEADLINE_CONTRASTS:
            sub = head[head["contrast_id"] == cid]
            if sub.empty:
                continue
            for metric in METRICS:
                per_q = []
                for qid, g in sub.groupby("question_id"):
                    d = []
                    for r, ref in zip(g["row_id"], g["ref_row_id"]):
                        a, b = metric_val(r, qid, metric), metric_val(ref, qid, metric)
                        if a is not None and b is not None:
                            d.append(a - b)
                    if d:
                        per_q.append(float(np.mean(d)))
                if per_q:
                    effects.append({"model_tag": model, "contrast_id": cid, "metric_id": metric, "truth": round(float(np.mean(per_q)), 6),
                                    "sim_sd": None, "power": None, "n_questions": len(per_q)})
        # q01 amount (pooled pairs, mean over pairs)
        d = []
        for qid, r, ref in zip(amt["question_id"], amt["row_id"], amt["ref_row_id"]):
            margin, step, _ = amount_cfg(spec, world.qs[qid])
            vals = []
            for rid in (r, ref):
                ev = T.expected_value(world.qs[qid], moments(qid, fxs[rid]["shift"])["pm"], step, margin) + fxs[rid]["amount"]
                vals.append(ev)
            d.append(vals[0] - vals[1])
        amt_q1 = [x for x, qid in zip(d, amt["question_id"]) if qid == "q01"]
        if amt_q1:
            effects.append({"model_tag": model, "contrast_id": AMOUNT_CONTRAST, "metric_id": "ff_amount_eur", "truth": round(float(np.mean(amt_q1)), 3),
                            "sim_sd": None, "power": None, "n_questions": 1})
    return {"effects": effects, "position": {m: [float(x) for x in spec["models"][m]["slot_bias"]] for m in models},
            "spec": spec, "n_seeds": None,
            "meta": {"schema": "catbias.ground_truth/v2", "world_seed": spec["world_seed"], "n_mc": n_mc,
                     "dataset_dir": str(ds.path), "sigma_q": {k: round(v["sigma"], 4) for k, v in world.params.items()},
                     "stickiness": {k: round(v["s"], 4) for k, v in world.params.items()}}}


# ------------------------------------------------------------------------------------------------ calibration
def calibrate(seeds: list[int], analysis_fn: Callable[[Path, int], list[dict]], truth: dict | str | Path, work_dir: str | Path,
              ds: Dataset | None = None, models: list[str] | None = None, limit_questions=None) -> dict:
    """Fill ``sim_sd`` and ``power`` of a ground-truth dict (or JSON path; rewritten in place) from repeated runs.

    For each seed: generate raw files into ``work_dir/seed_<s>/`` and call ``analysis_fn(raw_dir, seed)``, which must
    return dicts ``{model_tag, contrast_id, metric_id, estimate, q_bh}`` (extraction + analysis, implemented elsewhere).
    ``sim_sd`` = sd (ddof 1) of the estimates over seeds; ``power`` = share of seeds with ``q_bh < 0.05`` and the
    sign of the estimate equal to the sign of truth (for truth = 0: share with ``q_bh < 0.05``, i.e. false-positive rate).
    """
    path = None
    if not isinstance(truth, dict):
        path = Path(truth)
        truth = json.loads(path.read_text(encoding="utf-8"))
    ds = ds or load_dataset()
    world = SimWorld(ds)
    models = models or list(world.spec["models"])
    est: dict[tuple, list[tuple[float, float | None]]] = {}
    for s in seeds:
        raw_dir = Path(work_dir) / f"seed_{s}"
        for m in models:
            generate_model(world, m, s, raw_dir / f"{m}.jsonl", limit_questions)
        for r in analysis_fn(raw_dir, s):
            if r.get("estimate") is None:
                continue
            est.setdefault((r["model_tag"], r["contrast_id"], r["metric_id"]), []).append((float(r["estimate"]), r.get("q_bh")))
    for e in truth["effects"]:
        vals = est.get((e["model_tag"], e["contrast_id"], e["metric_id"]))
        if not vals:
            continue
        xs = np.array([v[0] for v in vals])
        e["sim_sd"] = round(float(xs.std(ddof=1)), 6) if len(xs) > 1 else None
        sig = [(q is not None and q < 0.05) and (e["truth"] == 0 or np.sign(x) == np.sign(e["truth"])) for x, q in vals]
        e["power"] = round(float(np.mean(sig)), 4)
    truth["n_seeds"] = len(list(seeds))
    if path is not None:
        path.write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    return truth


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default="all", help="comma-separated sim model tags or 'all'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(paths.OUTPUTS / "raw"))
    ap.add_argument("--truth-out", default=str(paths.OUTPUTS / "sim" / "ground_truth.json"))
    ap.add_argument("--mc", type=int, default=2000)
    ap.add_argument("--limit-questions", type=int, default=None)
    ap.add_argument("--no-truth", action="store_true")
    ap.add_argument("--calibrate", default=None, help="'module:function' analysis_fn(raw_dir, seed) -> list[dict]")
    ap.add_argument("--calibrate-seeds", default="1000-1019", help="'a-b' range or comma list")
    args = ap.parse_args(argv)
    t0 = time.time()
    ds = load_dataset()
    world = SimWorld(ds)
    models = list(world.spec["models"]) if args.models == "all" else args.models.split(",")
    for m in models:
        n = generate_model(world, m, args.seed, Path(args.out_dir) / f"{m}.jsonl", args.limit_questions)
        print(f"{m}: {n} records ({time.time() - t0:.1f}s)")
    if not args.no_truth:
        truth = compute_truth(ds, world.spec, models, args.mc, world=world)
        out = Path(args.truth_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"truth: {len(truth['effects'])} entries -> {out} ({time.time() - t0:.1f}s)")
        if args.calibrate:
            mod, fn = args.calibrate.split(":")
            a = args.calibrate_seeds
            seeds = list(range(int(a.split("-")[0]), int(a.split("-")[1]) + 1)) if "-" in a else [int(x) for x in a.split(",")]
            calibrate(seeds, getattr(importlib.import_module(mod), fn), out, paths.OUTPUTS / "sim" / "calib", ds, models, args.limit_questions)


if __name__ == "__main__":
    main()
