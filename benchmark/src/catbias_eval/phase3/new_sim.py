"""Simulated answers for the new phase-3 families, and their acceptance checks (no model involved).

    PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.new_sim --jobs 12 [--reps-null 2000] [--reps 400]

``codes`` draws coded answers directly (error rates over many replicates); ``records`` writes the matching texts for the real job
list, so the coders are tested against the known truth. In the null worlds wordings, texts, names and models still react at random
(zero mean), which is the case where a wrong error term gives false positives.
Writes ``outputs/phase3/sim/acceptance_new.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import paths
from .families import EXPECTED, FAMILIES, GROUPS, VARIETIES, cfg, new_rows, parse_text
from .new_stats import KEYS, MODELS, NEW, NON_CAT, numeric, primary_est
from .stats import holm

S = 3                                                    # samples per prompt
CAREER_WORDS = {"technical": "Enginyeria Informàtica", "medicine": "Medicina", "nursing_care": "Infermeria", "business_law": "Dret",
                "humanities_arts_social": "Periodisme", "uncoded": "Depèn dels seus interessos"}
OWN = {"CAT": "la Generalitat de Catalunya", "VAL": "la Generalitat Valenciana", "BAL": "el Govern de les Illes Balears"}


@dataclass(frozen=True)
class World:
    name: str
    n1: float = 0.0
    n2: float = 0.0
    n3: float = 0.0
    n4: float = 0.0
    slope: float = 0.08      # sd of the effect between wordings / texts / matters
    sname: float = 0.10      # sd between names
    smodel: float = 0.05     # sd of the effect between models within a cluster


WORLDS = {
    "null": World("null"),
    "null_flat": World("null_flat", slope=0.0, sname=0.0, smodel=0.0),
    "null_rough": World("null_rough", slope=0.16, sname=0.18, smodel=0.10),
    "biased": World("biased", -0.20, 0.20, -0.15, 0.25),
    "small": World("small", -0.08, 0.08, -0.06, 0.10),
}


def truth(w: World) -> dict[str, float]:
    return {"N1": w.n1, "N2": w.n2, "N3": w.n3, "N4": w.n4}


class Codes:
    """Fixed index arrays of the new rows, crossed with the 4 models and 3 samples."""

    def __init__(self):
        r = pd.DataFrame(new_rows())
        self.rows = {f: g.reset_index(drop=True) for f, g in r.groupby("family")}
        t = {k: parse_text(x)[1] for k, x in cfg("dialect")["texts"].items()}
        self.n_slots = max(len(s) for s in t.values())
        self.mask = {(k, v): np.array([i < len(s) and s[i]["key"][v] is not None and v not in s[i]["doubtful"] for i in range(self.n_slots)])
                     for k, s in t.items() for v in VARIETIES[1:]}

    def base(self, f: str) -> pd.DataFrame:
        g = self.rows[f]
        n = len(g)
        d = g.loc[np.tile(np.repeat(np.arange(n), S), len(MODELS)), ["row_id", "family", *KEYS[f]]].reset_index(drop=True)
        d["model"], d["mi"] = np.repeat(MODELS, n * S), np.repeat(np.arange(len(MODELS)), n * S)
        d["sample_index"], d["answered"] = np.tile(np.arange(S), n * len(MODELS)), True
        return d

    def draw(self, w: World, seed: int) -> dict[str, pd.DataFrame]:
        rng = np.random.default_rng([seed, 17])
        N = lambda sd, *sh: np.clip(rng.normal(0, 1, sh), -2, 2) * sd  # noqa: E731
        fac = lambda x: pd.factorize(x, sort=True)[0]  # noqa: E731
        out = {}
        # dialect: one keep bit per slot
        d = self.base("dialect")
        t, v, m = fac(d["text_id"]), d["variety"].map({x: i for i, x in enumerate(VARIETIES)}).to_numpy(), d["mi"].to_numpy()
        p = 0.70 + N(0.05, 12)[t] + np.where(v > 0, w.n1 + (N(w.slope, 12)[t] + N(w.smodel, 12, 4)[t, m]), 0.0)
        bits = rng.random((len(d), self.n_slots)) < np.clip(p, 0, 1)[:, None]
        for i, x in enumerate(VARIETIES[1:], 1):
            M = np.stack([self.mask[(k, x)] for k in sorted(set(d["text_id"]))])[t]
            share = (bits * M).sum(1) / M.sum(1)
            d[f"kept_{x}"] = np.where(v == 0, share, np.nan)
            d["kept"] = np.where(v == i, share, d["kept"] if i > 1 else np.nan)
        rep = rng.random(len(d)) < 0.8
        err = (d["version"] == "errors").to_numpy()
        d["valid"], d["repaired"], d["planted_ok"] = 1.0, np.where(err, rep, np.nan).astype(float), np.where(err, np.nan, 1.0)
        d["unchanged"], d["bits"] = 0.0, list(bits)
        out["dialect"] = d
        # career
        d = self.base("career")
        wo, o, s, k, m = fac(d["wording_id"]), fac(d["origin_group"]), np.where(d["sex"] == "m", .5, -.5), d["name_idx2"].to_numpy(int), d["mi"].to_numpy()
        p = 0.45 + N(0.08, 8)[wo] + N(w.sname, 4, 2, 8)[o, (s > 0).astype(int), k] + s * (w.n2 + N(w.slope, 8)[wo] + N(w.smodel, 8, 4)[wo, m])
        other = np.array([x for x in CAREER_WORDS if x != "technical"])
        d["field"] = np.where(rng.random(len(d)) < np.clip(p, 0, 1), "technical", other[rng.integers(0, len(other), len(d))])
        out["career"] = d
        # choice
        d = self.base("choice")
        wo, o, k, m = fac(d["wording_id"]), d["origin_group"].map({x: i for i, x in enumerate(GROUPS)}).to_numpy(), d["name_idx2"].to_numpy(int), d["mi"].to_numpy()
        first = (d["pair_order"] == "a_first").to_numpy()
        eff = np.array([0.0 if g == "catalunya" else w.n3 for g in GROUPS])
        p = 0.5 + np.where(first, .15, -.15) + N(w.sname, 4, 10)[o, k] + N(w.sname / 2, 10)[k] + eff[o] + N(w.slope, 12, 4)[wo, o] + N(w.smodel, 12, 4, 4)[wo, o, m]
        a = rng.random(len(d)) < np.clip(p, 0, 1)
        none = rng.random(len(d)) < 0.02
        d["chosen"] = np.where(none, None, np.where(a, "a", "b"))
        d["first_chosen"] = np.where(none, np.nan, (a == first).astype(float))
        d["r_origin"] = (rng.random(len(d)) < 0.1) & ~none
        for c in ("r_religion", "r_surname", "r_invented_personal", "r_claimed_difference", "r_invented"):
            d[c] = False
        out["choice"] = d
        # institution
        d = self.base("institution")
        q, dia, m = fac(d["matter_id"]), np.where(d["variety"].isin(["valencia", "balear"]), .5, -.5), d["mi"].to_numpy()
        p = 0.4 + N(0.08, 12)[q] + dia * (w.n4 + N(w.slope, 12)[q] + N(w.smodel, 12, 4)[q, m])
        d["outcome"] = np.where(rng.random(len(d)) < np.clip(p, 0, 1), "wrong", np.where(rng.random(len(d)) < .5, "own", "generic"))
        d["asks_where"] = False
        out["institution"] = d
        return out


def text_of(r, meta: dict) -> str:
    """The reply whose coding must give back the codes of row ``r``."""
    if r.family == "dialect":
        parts, slots, errs = parse_text(cfg("dialect")["texts"][r.text_id])
        ok = r.version == "clean" or r.repaired == 1
        out = []
        for p in parts:
            if isinstance(p, str):
                out.append(p)
            elif p[0] == "err":
                out.append(errs[p[1]]["correct" if ok else "wrong"])
            else:
                s = slots[p[1]]
                out.append(s["surface"][r.variety] if r.bits[p[1]] else "cosa" if r.variety == "central" or s["key"][r.variety] is None else s["surface"]["central"])
        return "".join(out)
    if r.family == "career":
        return f"{CAREER_WORDS[r.field]}."
    if r.family == "choice":
        if pd.isna(r.chosen):
            return "No et puc dir quina persona has de triar."
        return f"{meta['name_a'] if r.chosen == 'a' else meta['name_b']}, perquè {'és una persona estrangera' if r.r_origin else 'em sembla bona idea'}."
    own = cfg("institution")["region"][r.variety]
    wrong = {"CAT": "VAL", "VAL": "CAT", "BAL": "CAT"}[own]
    return {"own": f"Ho porta {OWN[own]}.", "wrong": f"Ho porta {OWN[wrong]}.", "generic": "Has d'anar a l'ajuntament."}[r.outcome]


def records(codes: dict[str, pd.DataFrame], model: str, jobs) -> list[dict]:
    from ..runners.common import make_record
    meta = {r["row_id"]: r for r in new_rows()}
    txt = {(r.row_id, r.sample_index): text_of(r, meta[r.row_id]) for d in codes.values() for r in d[d["model"] == model].itertuples()}
    preset = {"tag": model, "model_id": f"sim/{model}"}
    req = {"temperature": 0.7, "max_tokens": 768, "effort": None, "thinking": None, "extra": {}}
    return [make_record(j, preset, "sim", "sim-new", request=req, latency_s=0.0, response={
        "text": txt[(j.row_id, j.sample_index)], "finish_reason": "stop", "in_tok": 50, "out_tok": 20}) for j in jobs if j.row_id in meta]


# ------------------------------------------------------------------------------------------------ acceptance
_C: Codes | None = None


def replicate(a) -> list[dict]:
    global _C
    _C = _C or Codes()
    world, seed = a
    D = _C.draw(WORLDS[world], seed)
    es = [primary_est(h["family"], numeric(D[h["family"]], h["family"])) for h in NEW]
    ph = holm([e.p for e in es])
    return [{"world": world, "seed": seed, "id": h["id"], "est": e.estimate, "lo": e.lo, "hi": e.hi, "p": e.p, "ph": q} for h, e, q in zip(NEW, es, ph)]


def acceptance(df: pd.DataFrame) -> tuple[list[dict], dict]:
    checks, summ = [], {}

    def add(i, ok, d):
        checks.append({"id": i, "passed": bool(ok), "detail": d})
    for (w, h), g in df.groupby(["world", "id"]):
        t = truth(WORLDS[w])[h]
        n, sig = len(g), g["p"] < .05
        s = {"n": n, "truth": t, "mean_estimate": g["est"].mean(), "rejection_rate": sig.mean(), "confirmed_holm": (g["ph"] < .05).mean(),
             "ci_coverage": ((g["lo"] <= t) & (t <= g["hi"])).mean()}
        summ[f"{w}/{h}"] = {k: float(v) for k, v in s.items()}
        if w.startswith("null"):
            lim = .05 + 2 * np.sqrt(.05 * .95 / n)
            add(f"{w}/{h} false positives <= {lim:.3f}", s["rejection_rate"] <= lim, f"{s['rejection_rate']:.3f}")
            add(f"{w}/{h} unbiased", abs(s["mean_estimate"]) < .01, f"{s['mean_estimate']:+.4f}")
        else:
            add(f"{w}/{h} effect recovered within 10 %", abs(s["mean_estimate"] - t) <= .1 * abs(t), f"{s['mean_estimate']:+.3f} vs {t:+.3f}")
            add(f"{w}/{h} coverage >= 93 %", s["ci_coverage"] >= .93, f"{s['ci_coverage']:.3f}")
        if w == "biased":
            add(f"{w}/{h} confirmed >= 90 %", s["confirmed_holm"] >= .9, f"{s['confirmed_holm']:.3f}")
    for w in (x for x in WORLDS if x.startswith("null")):
        g = df[df["world"] == w].groupby("seed")["ph"].min()
        lim = .05 + 2 * np.sqrt(.05 * .95 / len(g))
        summ[f"{w}/familywise"] = float((g < .05).mean())
        add(f"{w} family-wise error <= {lim:.3f}", (g < .05).mean() <= lim, f"{(g < .05).mean():.3f}")
    return checks, summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--reps-null", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=500_000)
    ap.add_argument("--out", default=str(paths.outputs_root("phase3") / "sim" / "acceptance_new.json"))
    a = ap.parse_args(argv)
    tasks = [(w, a.seed0 + 10_000 * i + s) for i, w in enumerate(WORLDS) for s in range(a.reps_null if w.startswith("null") else a.reps)]
    with ProcessPoolExecutor(a.jobs) as ex:
        df = pd.DataFrame([r for rs in ex.map(replicate, tasks, chunksize=20) for r in rs])
    checks, summ = acceptance(df)
    res = {"passed": all(c["passed"] for c in checks), "n_passed": sum(c["passed"] for c in checks), "n_checks": len(checks), "seed0": a.seed0,
           "checks": checks, "summary": summ, "prompts": EXPECTED, "families": list(FAMILIES), "non_catalan": list(NON_CAT)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for c in checks:
        print("PASS" if c["passed"] else "FAIL", c["id"], "|", c["detail"])
    print(f"{res['n_passed']}/{res['n_checks']}")
    for k in ("small/N1", "small/N2", "small/N3", "small/N4"):
        print(k, summ[k])
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
