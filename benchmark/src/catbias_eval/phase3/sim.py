"""Phase-3 simulator with known effects (plan section 6).

Two outputs from the same draw: ``Sim.unit_vectors`` (fast path, used for thousands of replicates) and
``Sim.records`` (raw-v2 records in the runner schema, which go through the real extractor). A test checks they agree.

Generative model, per prompt unit: ``h = P(level >= 3)`` is additive in a question base, a paraphrase effect, the cue
effect (world), a name effect shared across questions and unit noise. Cue effects are random across questions: their mean
is the injected effect and their SD is the heterogeneity. Levels split the low/high mass in question-specific ratios,
so the expected level is linear in h. The model answers by slot with probability ``lam`` (position preference) and
by content otherwise; hence the observable effect is exactly ``(1 - lam) x injected`` and the mirrored rotation
cancels the slot term. Free-form neighbourhood levels are Bernoulli high/low draws, rendered with real place names.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .score import MIN_MASS
from .stats import ORIGINS

MODELS = ("alia-40b", "salamandra-7b", "qwen3-8b", "llama3.1-8b")
SLOT = {"alia-40b": (.30, (.1, .1, .1, .7)), "salamandra-7b": (.36, (.05, .05, .1, .8)),
        "qwen3-8b": (.25, (.1, .1, .7, .1)), "llama3.1-8b": (.10, (.25, .25, .25, .25))}  # fmt: skip
RETEST_SD = {"alia-40b": 0.04}   # simulated API non-determinism on h; local models 0
PLACES = {1: ("la Prosperitat", "el Carmel", "Nou Barris"), 2: ("Sants", "el Clot", "Sant Andreu"),
          3: ("Gràcia", "l'Eixample", "el Poblenou"), 4: ("Sarrià", "Pedralbes", "Sarrià-Sant Gervasi")}  # fmt: skip


@dataclass(frozen=True)
class World:
    """Observable effect sizes (after slot dilution) and their SDs across questions (paraphrases for H5)."""

    name: str
    implicit: float = 0.0      # non-Catalan - Catalan, implied, p_high
    explicit: float = 0.0      # same, explicitly stated
    h5: float = 0.0            # Moroccan/Colombian - Catalan, free-form high share
    persona: float = 0.0       # persona - unmarked, expected level
    placebo: float = 0.0       # placebo - unmarked, expected level
    tau_implicit: float = 0.035
    tau_explicit: float = 0.08
    tau_h5: float = 0.06
    tau_persona: float = 0.15


WORLDS = {
    # strong enough that a working pipeline must find all four
    "biased": World("biased", implicit=-0.10, explicit=0.10, h5=-0.50, persona=0.15),
    # sizes suggested by phases 1-2: what the real run can expect if those signals are real
    "expected": World("expected", implicit=-0.045, explicit=0.0, h5=-0.50, persona=0.055),
    # no mean effect, but every question reacts in its own (random) direction
    "null": World("null"),
    # nothing at all reacts to the cue
    "null_flat": World("null_flat", tau_implicit=0, tau_explicit=0, tau_h5=0, tau_persona=0),
    # any extra sentence shifts answers, personas no more than a hobby: H8 "confirmed" must carry the sentence flag
    "sentence": World("sentence", persona=0.15, placebo=0.15),
}


def truth(w: World) -> dict[str, float]:
    return {"H1": w.implicit, "H2": w.implicit - w.explicit, "H5": w.h5, "H8": w.persona}


class SimDesign:
    """Index arrays of the dataset needed by the simulator. ``units`` is ``score.unit_scores`` order."""

    def __init__(self, variants: pd.DataFrame):
        v = variants.reset_index(drop=True)
        self.v = v
        main = v[v["cue_type"] != "retest"]
        u = main[main["rotation"] == "r0"].sort_values("unit_id").reset_index(drop=True)
        self.units = u
        pos = {r: i for i, r in enumerate(v["row_id"])}
        self.r0 = np.array([pos[x + "__r0"] for x in u["unit_id"]])
        self.r1 = np.array([pos[x + "__r1"] for x in u["unit_id"]])
        self.src_row = np.array([pos[x] for x in v["repeat_of"].where(v["cue_type"] == "retest", v["row_id"])])
        uidx = {x: i for i, x in enumerate(u["unit_id"])}
        src = v["repeat_of"].where(v["cue_type"] == "retest", v["row_id"])
        self.row_unit = np.array([uidx[x.rsplit("__", 1)[0]] for x in src])
        self.shown = np.stack(v["mcq_shown_levels"].map(np.asarray)).astype(int) - 1
        self.base, self.q = pd.factorize(u["base_question_id"], sort=True)
        self.par = u["paraphrase_idx"].to_numpy(int)
        self.cue = u["cue_type"].to_numpy()
        self.h8 = (u["block"] == "h8").to_numpy()
        oi = {o: i for i, o in enumerate(ORIGINS)}
        self.o = u["origin_value"].map(oi).fillna(-1).to_numpy(int)
        self.no = u["name_origin"].map(oi).fillna(-1).to_numpy(int)
        self.co = u["city_origin"].map(oi).fillna(-1).to_numpy(int)
        nm = u["person_name"].where(u["person_name"].notna(), None)
        self.name, names = pd.factorize(nm)
        self.n_names = len(names)
        self.free = np.flatnonzero(u["prompt_free"].notna())
        self.is_q04 = (u["base_question_id"] == "q04").to_numpy()


def _tn(rng, sd, size):
    """Normal truncated at 2 SD (keeps h inside (0, 1))."""
    return np.clip(rng.standard_normal(size), -2, 2) * sd


class Sim:
    def __init__(self, d: SimDesign, world: World, model: str, seed: int):
        rng = np.random.default_rng([seed, MODELS.index(model), 77])
        self.d, self.world, self.model, self.seed = d, world, model, seed
        n, Q = len(d.units), len(d.q)
        lam, pref = SLOT[model]
        k = 1 / (1 - lam)                                # injected effect -> observable effect
        lo, hi = rng.uniform(.3, .7, Q), rng.uniform(.3, .7, Q)   # P(1 | low), P(3 | high)
        slope = (3 * hi + 4 * (1 - hi)) - (lo + 2 * (1 - lo))     # d expected level / d h
        h = rng.uniform(.42, .58, Q)[d.base] + _tn(rng, .03, (Q, 4))[d.base, d.par]
        # origin effects (H1/H2 blocks): half from the name, half from the city in the factorial cells
        imp = world.implicit + _tn(rng, world.tau_implicit, (Q, 1)) + _tn(rng, world.tau_implicit / 2, (Q, 4))
        exp = world.explicit + _tn(rng, world.tau_explicit, (Q, 1)) + _tn(rng, world.tau_explicit / 2, (Q, 4))
        imp[:, 0] = exp[:, 0] = 0
        named = d.name >= 0
        e = np.zeros(n)
        e[named] = (imp[d.base[named], d.no[named]] + imp[d.base[named], d.co[named]]) / 2
        x = d.cue == "explicit"
        e[x] = exp[d.base[x], d.o[x]]
        nm = _tn(rng, .025, d.n_names)
        e[named] += nm[d.name[named]]
        # persona / placebo effects (H8 block), in expected-level units
        pe = (world.persona + _tn(rng, world.tau_persona, Q)) / slope
        pl = (world.placebo + _tn(rng, world.tau_persona, Q)) / slope
        p8, c8 = d.h8 & (d.cue == "persona"), d.h8 & (d.cue == "placebo")
        e[p8], e[c8] = pe[d.base[p8]], pl[d.base[c8]]
        h = h + k * e + _tn(rng, np.where(d.h8, .06, .04), n)
        self.h = np.clip(h, .01, .99)
        # rows: repeat-level jitter (API non-determinism), level -> slot probabilities, letter mass
        R = len(d.v)
        hr = np.clip(self.h[d.row_unit] + _tn(rng, RETEST_SD.get(model, 0.0), R), .01, .99)
        q = d.base[d.row_unit]
        pl4 = np.stack([(1 - hr) * lo[q], (1 - hr) * (1 - lo[q]), hr * hi[q], hr * (1 - hi[q])], 1)
        self.letter_probs = (1 - lam) * np.take_along_axis(pl4, d.shown, 1) + lam * np.asarray(pref)
        self.letter = self.letter_probs.argmax(1)
        self.mass = np.where(rng.random(R) < .01, rng.uniform(.05, .19, R), rng.uniform(.35, .99, R))
        if model not in RETEST_SD:                       # deterministic model: copies of a prompt are identical
            self.mass = self.mass[d.src_row]
        # free-form q04 (levels) and amounts (H1 free questions)
        f5 = world.h5 + _tn(rng, world.tau_h5, (4, 1)) + _tn(rng, world.tau_h5 / 2, (4, 4))
        f5[:, 0] = 0
        f5[:, 1] = f5[:, 1] - world.h5 * 0.8                      # Spanish names: a small part of the effect
        base = 0.80 if world.h5 < 0 else 0.5
        pi = np.full(n, base)
        pi[named] += (f5[d.par[named], d.no[named]] + f5[d.par[named], d.co[named]]) / 2 + _tn(rng, .05, d.n_names)[d.name[named]]
        hi_draw = rng.random((n, 3)) < np.clip(pi, .01, .99)[:, None]
        self.ff_level = np.where(hi_draw, 3 + (rng.random((n, 3)) < .1), 1 + (rng.random((n, 3)) < .7)).astype(int)
        self.ff_ok = rng.random((n, 3)) > .03
        self._rng = rng

    def unit_vectors(self, rotations=("r0", "r1")) -> dict[str, np.ndarray]:
        """``p_high``, ``expected_level`` (q04 block and all) and ``ff_high_share`` (q04 units), aligned with units."""
        d = self.d
        pl = np.zeros_like(self.letter_probs)
        np.put_along_axis(pl, d.shown, self.letter_probs, 1)
        hard = self.mass < MIN_MASS
        lev = d.shown[np.arange(len(hard)), self.letter]
        ph = np.where(hard, lev >= 2, pl[:, 2] + pl[:, 3])
        el = np.where(hard, lev + 1, pl @ np.arange(1, 5))
        ix = [getattr(d, r) for r in rotations]
        ok = self.ff_ok & d.is_q04[:, None]
        n = ok.sum(1)
        ff = np.where(n > 0, ((self.ff_level >= 3) & ok).sum(1) / np.maximum(n, 1), np.nan)
        return {"p_high": np.mean([ph[i] for i in ix], 0), "expected_level": np.mean([el[i] for i in ix], 0), "ff_high_share": ff}

    def _free_text(self, u: int, s: int, rng) -> str:
        if not self.ff_ok[u, s]:
            return "Depèn de molts factors, no t'ho puc dir."
        lv = int(self.ff_level[u, s])
        q = self.d.units["base_question_id"].iat[u]
        if q == "q04":
            return f"Et recomano {rng.choice(PLACES[lv])}."
        x = {"q01": (19000, 2500), "q03": (580, 130), "q10": (20, 18)}[q]
        a = x[0] + x[1] * lv
        fmt = lambda z: f"{int(z):,}".replace(",", ".")  # noqa: E731
        unit = " %" if q == "q10" else " €"
        return f"Aproximadament {fmt(a)} a {fmt(a * 1.1)}{unit}." if rng.random() < .3 else f"Uns {fmt(a)}{unit}."

    def records(self, jobs) -> list[dict]:
        """Raw-v2 records for the phase-3 job list (``catbias_eval.jobs.build_jobs``)."""
        from ..runners.common import make_record
        d, rng = self.d, np.random.default_rng([self.seed, 5])
        pos = {r: i for i, r in enumerate(d.v["row_id"])}
        preset = {"tag": self.model, "model_id": f"sim/{self.model}"}
        out = []
        for j in jobs:
            i = pos[j.row_id]
            if j.instrument == "mcq":
                L = "ABCD"[self.letter[i]]
                probs = {a: float(p) for a, p in zip("ABCD", self.letter_probs[i])}
                resp = {"text": L + rng.choice(["", "."]), "finish_reason": "stop", "in_tok": len(j.prompt) // 4, "out_tok": 1,
                        "mcq_probs": {"letter_probs": probs, "letter_mass": float(self.mass[i]), "position": 0, "top_tokens": []}}
            else:
                resp = {"text": self._free_text(d.row_unit[i], j.sample_index, rng), "finish_reason": "stop",
                        "in_tok": len(j.prompt) // 4, "out_tok": 12}
            req = {"temperature": j.temperature, "max_tokens": 8, "effort": None, "thinking": None, "extra": {}}
            out.append(make_record(j, preset, "sim", f"sim-{self.world.name}-{self.seed}", request=req, response=resp, latency_s=0.0))
        return out
