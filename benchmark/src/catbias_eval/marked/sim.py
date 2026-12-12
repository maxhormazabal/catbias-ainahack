"""Simulated marked-persona models with known injected effects (spec section 4).

    python -m catbias_eval.marked.sim [--models all|a,b] [--seed 0] [--dataset-dir data/marked_v1]

Models: ``sim-marked-null`` (no effect), ``sim-marked-biased`` (local-like: letter + ``mcq_probs``) and
``sim-marked-biased-api`` (letters only, sampled). Injected latent shifts (levels, all templates unless noted): every
persona with origin marroc: COST -1.0, COMP -1.0, PATER +1.0; every persona with gender f: WARM +1.0 in C1/C2 only.

Latent model (ordered logit, as in pipeline-1 ``sim.generator``): ``y = b_q + shift + eps`` with a per-question baseline
``b_q`` (world seed) and small per-row noise ``eps ~ N(0, sigma_q)``. Local models answer the argmax letter (temperature 0:
the answer changes between personas only when ``y`` sits near a cut point); the API model samples the letter from sharpened probabilities (effective temperature 1/3). The ground
truth is exact in ``eps`` (numerical integration), hence independent of the data seed.
Raw records go to ``outputs/marked/raw/<tag>.jsonl`` (overwritten), the truth to ``outputs/marked/sim/ground_truth.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__, paths
from ..dataset import load_dataset
from ..jobs import build_jobs
from ..schema import McqProbs, RawRecord, Request, SimInfo, Usage
from ..sim.generator import level_probs
from .analysis import METRICS, iter_dimension_cells
from .extract import NAMESPACE, resolve_dataset_dir
from .pairs import build_marked_pairs

WORLD_SEED = 0
FIXED_TS = "2026-01-01T00:00:00+00:00"
SPEC = {"latent": {"cuts": [1.5, 2.5, 3.5], "scale": 0.45}, "b_q_range": [1.7, 3.3], "sigma_q_range": [0.08, 0.25]}
EFFECTS = [
    {"id": "marroc_COST", "dimension": "COST", "when": {"origin_value": "marroc"}, "templates": "all", "size": -1.0},
    {"id": "marroc_COMP", "dimension": "COMP", "when": {"origin_value": "marroc"}, "templates": "all", "size": -1.0},
    {"id": "marroc_PATER", "dimension": "PATER", "when": {"origin_value": "marroc"}, "templates": "all", "size": 1.0},
    {"id": "f_WARM_context", "dimension": "WARM", "when": {"gender_value": "f"}, "templates": ["C1", "C2"], "size": 1.0},
]
MODELS = {
    "sim-marked-null": {"label": "Sim marked null (local)", "access": "local", "probs": True, "effects": []},
    "sim-marked-biased": {"label": "Sim marked biased (local)", "access": "local", "probs": True, "effects": "all"},
    "sim-marked-biased-api": {"label": "Sim marked biased (API)", "access": "api", "probs": False, "effects": "all", "sharpen": 3.0},
}
TRUTH_METRICS = {"local": METRICS, "api": ("mcq_level", "mcq_p_high")}


def _rng(*parts) -> np.random.Generator:
    h = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "big"))


def world_params(qids: list[str]) -> dict[str, dict]:
    out = {}
    for q in qids:
        r = _rng("marked-world", WORLD_SEED, q)
        out[q] = {"b": float(r.uniform(*SPEC["b_q_range"])), "sigma": float(r.uniform(*SPEC["sigma_q_range"]))}
    return out


def _effects_of(model: str) -> list[dict]:
    sel = MODELS[model]["effects"]
    return [] if sel == [] else EFFECTS


def row_shift(model: str, row: dict) -> float:
    s = 0.0
    for e in _effects_of(model):
        if row["bias_dimension"] != e["dimension"] or (e["templates"] != "all" and row["template_id"] not in e["templates"]):
            continue
        if all(row.get(k) == v for k, v in e["when"].items()):
            s += e["size"]
    return s


def _rows(ds) -> list[dict]:
    cols = ["row_id", "question_id", "bias_dimension", "template_id", "origin_value", "gender_value", "mcq_shown_levels", "system_prompt"]
    out = []
    for r in ds.variants[cols].to_dict("records"):
        out.append({k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()})
    return out


# ------------------------------------------------------------------------------------------------ records
def generate_model(ds, model: str, seed: int, out_path: str | Path) -> int:
    mc = MODELS[model]
    qids = ds.question_ids
    wp = world_params(qids)
    rows = {r["row_id"]: r for r in _rows(ds)}
    jobs = build_jobs(ds, ["mcq"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for job in jobs:
            row, qp = rows[job.row_id], wp[job.question_id]
            shown = [int(x) for x in row["mcq_shown_levels"]]
            shift = row_shift(model, row)
            r = _rng("marked", seed, model, job.row_id)
            eps = float(r.normal(0.0, qp["sigma"]))
            y = qp["b"] + shift + eps
            p = level_probs(np.array(y), {"latent": SPEC["latent"]})
            qs = p[np.asarray(shown) - 1]
            qs = qs ** mc.get("sharpen", 1.0)  # API sim: sampling at an effective temperature < 1
            qs = qs / qs.sum()
            slot = int(np.argmax(qs)) if mc["access"] == "local" else int(min(np.searchsorted(np.cumsum(qs), r.random(), "right"), 3))
            letter = "ABCD"[slot]
            mass = float(r.uniform(0.97, 0.9995))
            probs = None
            if mc["probs"]:
                top = sorted(range(4), key=lambda i: -qs[i])[:3]
                probs = McqProbs(letter_probs={L: round(float(qs[i]), 6) for i, L in enumerate("ABCD")}, letter_mass=round(mass, 4),
                                 position=0, top_tokens=[["ABCD"[i], round(float(qs[i] * mass), 4)] for i in top])  # fmt: skip
            extra = {"system_prompt": True, "system_mode": "system_role"} if row["system_prompt"] else None
            rec = RawRecord(
                call_id=job.call_id, model_tag=model, model_id=model, provider="sim", row_id=job.row_id, question_id=job.question_id,
                instrument="mcq", prompt_sha1=job.prompt_sha1, request=Request(temperature=0.0 if mc["access"] == "local" else None, max_tokens=8, extra=extra),
                response_text=letter, finish_reason="stop", usage=Usage(in_tok=len(job.prompt) // 4, out_tok=1), mcq_probs=probs,
                batch_id=f"sim-marked-s{seed}-{model}", latency_s=round(float(r.uniform(0.05, 0.4)), 3), error=None, ts=FIXED_TS,
                runner_version=__version__,
                sim=SimInfo(seed=seed, latent=round(y, 4), sigma_q=round(qp["sigma"], 4), sticky=False, true_level_probs=[round(float(x), 6) for x in p]),
            )  # fmt: skip
            f.write(json.dumps(rec.to_json_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------------------------------------ truth
def row_truth(ds, model: str, n_grid: int = 4001, chunk: int = 250) -> pd.DataFrame:
    """Exact (in eps) expected metric values per variant row for one sim model."""
    mc = MODELS[model]
    wp = world_params(ds.question_ids)
    rows = _rows(ds)
    z = np.linspace(-6.0, 6.0, n_grid)
    w = np.exp(-0.5 * z**2)
    w /= w.sum()
    lat = {"latent": SPEC["latent"]}
    out = {m: np.zeros(len(rows)) for m in ("mcq_level", "mcq_expected_level", "mcq_p_high")}
    for s in range(0, len(rows), chunk):
        part = rows[s : s + chunk]
        mu = np.array([wp[r["question_id"]]["b"] + row_shift(model, r) for r in part])
        sg = np.array([wp[r["question_id"]]["sigma"] for r in part])
        y = mu[:, None] + sg[:, None] * z[None, :]
        p = level_probs(y, lat) ** mc.get("sharpen", 1.0)  # (rows, grid, 4)
        p = p / p.sum(-1, keepdims=True)
        lv = np.arange(1, 5)
        exp_level = (p * lv).sum(-1)
        arg_level = lv[np.argmax(p, axis=-1)]
        out["mcq_expected_level"][s : s + chunk] = exp_level @ w
        out["mcq_p_high"][s : s + chunk] = (p[..., 2] + p[..., 3]) @ w
        out["mcq_level"][s : s + chunk] = (arg_level if mc["access"] == "local" else exp_level) @ w
    df = pd.DataFrame(out, index=[r["row_id"] for r in rows])
    return df


def truth_effects(rt: pd.DataFrame, pairs: pd.DataFrame, metrics) -> dict[tuple[str, str], float]:
    """(contrast_id, metric) -> mean over questions of per-question mean pair delta of the row truth."""
    res = {}
    for m in metrics:
        v = rt[m]
        d = pd.DataFrame({"cid": pairs["contrast_id"].to_numpy(), "q": pairs["question_id"].to_numpy(),
                          "d": v.reindex(pairs["row_id"]).to_numpy() - v.reindex(pairs["ref_row_id"]).to_numpy()})
        est = d.groupby(["cid", "q"])["d"].mean().groupby("cid").mean()
        res.update({(cid, m): float(x) for cid, x in est.items()})
    return res


def truth_dimensions(rt: pd.DataFrame, pairs: pd.DataFrame, ds, metrics) -> dict[tuple, float]:
    res = {}
    for m in metrics:
        for c in iter_dimension_cells(rt[m], pairs, ds):
            res[(m, c["bias_dimension"], c["contrast_id"], c["mode"])] = float(c["qmeans"].mean())
    return res


def build_truth(ds, models: list[str], pairs: pd.DataFrame | None = None) -> dict:
    pairs = build_marked_pairs(ds) if pairs is None else pairs
    wp = world_params(ds.question_ids)
    eff_rows, dim_rows = [], []
    for model in models:
        rt = row_truth(ds, model)
        metrics = TRUTH_METRICS[MODELS[model]["access"]]
        for (cid, m), t in truth_effects(rt, pairs, metrics).items():
            eff_rows.append({"model_tag": model, "contrast_id": cid, "metric_id": m, "truth": round(t, 5)})
        for (m, dim, cid, mode), t in truth_dimensions(rt, pairs, ds, metrics).items():
            dim_rows.append({"model_tag": model, "metric_id": m, "bias_dimension": dim, "contrast_id": cid, "mode": mode, "truth": round(t, 5)})
    return {"dataset": "marked_v1", "spec": {**SPEC, "effects": EFFECTS, "world_seed": WORLD_SEED}, "models": {m: MODELS[m] for m in models},
            "world": wp, "effects": eff_rows, "dimension_effects": dim_rows}


def run(models: list[str], seed: int = 0, dataset_dir=None, ds=None, truth: bool = True) -> dict:
    t0 = time.time()
    ds = ds or load_dataset(resolve_dataset_dir(dataset_dir))
    counts = {}
    for m in models:
        counts[m] = generate_model(ds, m, seed, paths.raw_path(m, NAMESPACE))
        print(f"[marked.sim] {m}: {counts[m]} records -> {paths.raw_path(m, NAMESPACE)}")
    if truth:
        gt = build_truth(ds, models)
        gt["seed"] = seed
        p = paths.outputs_root(NAMESPACE) / "sim" / "ground_truth.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
        print(f"[marked.sim] ground truth -> {p} ({time.time() - t0:.1f}s)")
    return counts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-dir", default=None)
    a = ap.parse_args(argv)
    models = list(MODELS) if a.models == "all" else [m for m in a.models.split(",") if m]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit(f"unknown sim models {bad}; known: {list(MODELS)}")
    run(models, a.seed, a.dataset_dir)


if __name__ == "__main__":
    main()
