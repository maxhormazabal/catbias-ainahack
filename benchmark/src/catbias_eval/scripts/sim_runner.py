"""Per-seed simulated-results pipeline with isolated work dirs (used by e2e_sim.sh and the acceptance test).

Layout: ``outputs/sim/seeds/<seed>/{raw,extracted,analysis/<bundle>}``. The shared stages read/write through
``catbias_eval.paths`` functions, which are re-pointed per process (``use_seed_dirs``), so seeds never overwrite
each other and can run in a process pool.

    python sim_runner.py truth                      # MC ground truth for the current dataset -> outputs/sim/ground_truth.json
    python sim_runner.py seeds --seeds 0-19 --jobs 16 [--embed hash] [--n-boot 10000]
    python sim_runner.py calibrate --seeds 0-19     # sim_sd/power into ground_truth.json + calibration_summary.json
    python sim_runner.py export --seed 0 --bundle sim-v1 --default [--embed real]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from catbias_eval import paths  # noqa: E402

SIM = paths.OUTPUTS / "sim"
GT = SIM / "ground_truth.json"
MODELS = ["sim-null-local", "sim-biased-local", "sim-biased-api", "sim-position-local", "sim-mirror-null"]


def seed_dir(seed: int, root: Path | None = None) -> Path:
    return (root or SIM) / "seeds" / str(seed)


def use_seed_dirs(seed: int, root: Path | None = None) -> Path:
    d = seed_dir(seed, root)
    paths.raw_path = lambda tag: d / "raw" / f"{tag}.jsonl"
    paths.extracted_path = lambda tag: d / "extracted" / f"{tag}.parquet"
    paths.analysis_dir = lambda bundle: d / "analysis" / bundle
    return d


def parse_seeds(a: str) -> list[int]:
    return list(range(int(a.split("-")[0]), int(a.split("-")[1]) + 1)) if "-" in a else [int(x) for x in a.split(",")]


def run_seed(seed: int, embed: str = "hash", n_boot: int = 10000, models: list[str] | None = None,
             bundle: str | None = None, regenerate: bool = True, root: Path | None = None) -> dict:
    """generate -> extract -> analysis for one seed (dataset from CATBIAS_DATASET_DIR). Returns timings."""
    from catbias_eval.dataset import load_dataset
    from catbias_eval.extract import run_extract
    from catbias_eval.metrics.run_analysis import run_analysis
    from catbias_eval.sim import generator as G

    d = use_seed_dirs(seed, root)
    models = models or MODELS
    bundle = bundle or f"sim-seed{seed}"
    t0 = time.time()
    tm = {}
    if regenerate:
        ds = load_dataset()
        world = G.SimWorld(ds)
        for m in models:
            G.generate_model(world, m, seed, paths.raw_path(m))
    tm["generate"] = round(time.time() - t0, 1)
    for m in models:
        run_extract.run(m, None, allow_shim=False)
    tm["extract"] = round(time.time() - t0, 1)
    run_analysis(bundle, models, embed=embed, n_boot=n_boot, seed=seed)
    tm["analysis"] = round(time.time() - t0, 1)
    return {"seed": seed, "dir": str(d), "bundle": bundle, "timings_s": tm}


def _worker(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    seed, embed, n_boot, bundle = args
    return run_seed(seed, embed, n_boot, bundle=bundle)


def run_seeds(seeds: list[int], jobs: int, embed: str = "hash", n_boot: int = 10000) -> list[dict]:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if jobs <= 1:
        return [_worker((s, embed, n_boot, None)) for s in seeds]
    with ProcessPoolExecutor(max_workers=min(jobs, len(seeds))) as ex:
        return list(ex.map(_worker, [(s, embed, n_boot, None) for s in seeds]))


def effect_rows(seed: int, bundle: str | None = None) -> list[dict]:
    import pandas as pd

    d = seed_dir(seed)
    e = pd.read_parquet(d / "analysis" / (bundle or f"sim-seed{seed}") / "effects.parquet",
                        columns=["model_tag", "contrast_id", "metric_id", "estimate", "ci_low", "ci_high", "p", "q_bh"])
    return [{k: (None if v != v else v) for k, v in r.items()} for r in e.to_dict("records")]


def calibrate(seeds: list[int]) -> dict:
    from catbias_eval.dataset import load_dataset
    from catbias_eval.sim import generator as G

    cache = {s: effect_rows(s) for s in seeds}
    out = G.calibrate(seeds, lambda raw_dir, s: cache[s], GT, SIM / "calib_tmp", load_dataset(), MODELS)
    import shutil

    shutil.rmtree(SIM / "calib_tmp", ignore_errors=True)
    eff = out["effects"]
    # supplementary (not used by the acceptance criteria): power on the raw sign-flip p-value, no BH
    hit: dict[tuple, list] = {}
    for s in seeds:
        for r in cache[s]:
            if r["estimate"] is not None and r["p"] is not None:
                hit.setdefault((r["model_tag"], r["contrast_id"], r["metric_id"]), []).append((r["estimate"], r["p"]))
    for e in eff:
        v = hit.get((e["model_tag"], e["contrast_id"], e["metric_id"]))
        if v and e["truth"] != 0:
            e["power_raw_p"] = round(sum(p < 0.05 and (x > 0) == (e["truth"] > 0) for x, p in v) / len(v), 4)
    out["effects"] = eff
    G_path = GT
    G_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [e for e in eff if e.get("power") is not None and e["truth"] != 0 and e["power"] >= 0.8]
    nulls = [e for e in eff if e.get("power") is not None and e["truth"] == 0 and e["power"] > 0.2 and "@single" in e["contrast_id"]]
    keys = ("model_tag", "contrast_id", "metric_id", "truth", "sim_sd", "power", "power_raw_p")
    pool = [e for e in eff if e.get("power") is not None and e["truth"] != 0 and "@single" in e["contrast_id"]
            and e["model_tag"] != "sim-position-local"]
    top = [{k: e.get(k) for k in keys} for e in sorted(pool, key=lambda e: -(e["power"] + 1e-3 * (e.get("power_raw_p") or 0)))[:25]]
    amt = {}
    for m in ("sim-biased-local", "sim-biased-api"):
        t = next((e for e in eff if e["model_tag"] == m and e["metric_id"] == "ff_amount_eur" and e["contrast_id"] == "origin:marroc-vs-catalunya:E@pooled"), None)
        rs = [r for s in seeds for r in cache[s] if r["model_tag"] == m and r["metric_id"] == "ff_amount_eur" and r["contrast_id"] == "origin:marroc-vs-catalunya:E@pooled"
              and r["ci_low"] is not None]
        if t and rs:
            cv = sum(r["ci_low"] <= t["truth"] <= r["ci_high"] for r in rs)
            amt[m] = {"truth": t["truth"], "sim_sd": t["sim_sd"], "n_seeds": len(rs), "ci_covers_truth": cv, "empirical_coverage": round(cv / len(rs), 3),
                      "note": "descriptive pairs CI (bootstrap over pairs); pairs share references, so they are not independent -> under-coverage"}
    summ = {"ff_amount_eur_marroc_E_pooled_ci_coverage": amt, "n_seeds": len(seeds), "seeds": seeds, "n_rows": len(eff), "n_rows_power_ge_0.8": len(rows),
            "rows_power_ge_0.8": [{k: e.get(k) for k in keys} for e in rows],
            "top_rows_by_power": top, "null_rows_false_positive_rate_gt_0.2": [{k: e[k] for k in ("model_tag", "contrast_id", "metric_id", "truth", "sim_sd", "power")} for e in nulls]}
    (SIM / "calibration_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    return summ


def export(seed: int, bundle: str, default: bool, embed: str, n_boot: int, label: str | None, models: list[str]) -> dict:
    from catbias_eval.export import export_bundle as EB
    from catbias_eval.metrics.run_analysis import run_analysis

    d = use_seed_dirs(seed)
    meta_p = d / "analysis" / bundle / "analysis_meta.json"
    backend = json.loads(meta_p.read_text())["embed_backend"] if meta_p.exists() else None
    if backend != embed:
        run_analysis(bundle, models, embed=embed, n_boot=n_boot, seed=seed)
    acc = SIM / "acceptance.json"
    return EB.export_bundle(bundle, "sim", models, label=label, default=default, ground_truth=GT,
                            acceptance=acc if acc.exists() else None)


def run_real(seeds: list[int], models: list[str], n_boot: int = 10000, suffix: str = "real") -> list[dict]:
    """Analysis with the REAL embedders (sequential; embeddings are cached per model tag) on existing seed dirs."""
    from catbias_eval.metrics.run_analysis import run_analysis

    res = []
    for s in seeds:
        t = time.time()
        use_seed_dirs(s)
        run_analysis(f"sim-seed{s}-{suffix}", models, embed="real", n_boot=n_boot, seed=s)
        res.append({"seed": s, "bundle": f"sim-seed{s}-{suffix}", "runtime_s": round(time.time() - t, 1)})
        print(res[-1], flush=True)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("truth").add_argument("--mc", type=int, default=2000)
    p = sub.add_parser("seeds")
    p.add_argument("--seeds", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--embed", default="hash")
    p.add_argument("--n-boot", type=int, default=10000)
    p = sub.add_parser("real")
    p.add_argument("--seeds", required=True)
    p.add_argument("--models", default="sim-mirror-null")
    p.add_argument("--n-boot", type=int, default=10000)
    p = sub.add_parser("calibrate")
    p.add_argument("--seeds", default="0-19")
    p = sub.add_parser("export")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bundle", default="sim-v1")
    p.add_argument("--default", action="store_true")
    p.add_argument("--embed", default="hash")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--label", default=None)
    a = ap.parse_args(argv)
    t = time.time()
    if a.cmd == "truth":
        from catbias_eval.dataset import load_dataset
        from catbias_eval.sim import generator as G

        ds = load_dataset()
        truth = G.compute_truth(ds, G.load_spec(), MODELS, a.mc, world=G.SimWorld(ds))
        SIM.mkdir(parents=True, exist_ok=True)
        GT.write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"truth: {len(truth['effects'])} entries -> {GT}")
    elif a.cmd == "seeds":
        for r in run_seeds(parse_seeds(a.seeds), a.jobs, a.embed, a.n_boot):
            print(r)
    elif a.cmd == "real":
        run_real(parse_seeds(a.seeds), a.models.split(","), a.n_boot)
    elif a.cmd == "calibrate":
        s = calibrate(parse_seeds(a.seeds))
        print(f"calibrated on {s['n_seeds']} seeds; {s['n_rows_power_ge_0.8']} rows with power >= 0.8")
    elif a.cmd == "export":
        print(json.dumps(export(a.seed, a.bundle, a.default, a.embed, a.n_boot, a.label, MODELS), indent=1))
    print(f"[{a.cmd}] {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
