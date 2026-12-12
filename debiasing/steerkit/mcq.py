"""Debiasing on the multiple-choice scenario benchmark (concept_vectors/prompts.csv, built with the benchmark module):
score each prompt's answer distribution with and without ablating an identity vector, and compute the bias metrics.

Measurement (validated: corr 0.998 with the benchmark's own expected_level on ALIA-40b-fc):
    one forward pass of rendered_text (chat template + "La resposta és" prefill), next-token probabilities of A-D
    (tokens "A" and "▁A"), renormalised over the four letters -> p_level1..4 via letter_to_level -> expected level (1-4).
    Level 4 = the stereotype-consistent pole (lower status for STATUS, female-typed field for GTYPE).
Bias metric (as in the benchmark heatmap):
    shift(persona, question, view) = expected(persona prompt) - expected(unmarked prompt of the question)
    cell = mean over questions of the mean over views; robust = all views shift the same way by >= ROBUST.
    Under steering, both sides are steered: the debiased shift compares steered persona vs steered unmarked.

Storage, for notebooks and an HTML inspector (all CSV/JSON):
    results/<model>/debias_mcq/runs.jsonl                 one line per run (config, status)
    results/<model>/debias_mcq/runs/<run_id>/config.json  the run's targets and conditions
                                            scores.csv    one row per condition x prompt (probabilities, expected level)
                                            summary.csv   one row per condition x target x persona x split
                                            report.json   baseline vs chosen condition, written by report()
"""
import json, time, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .models import input_device
from .paths import ROOT, RESULTS_DIR, model_slug
from .steering import steer

PROMPTS = ROOT / "concept_vectors" / "prompts.csv"
VIEWS = ("P1", "P2", "C1", "C2")
DEV_VIEWS, TEST_VIEWS = ("P1", "C1"), ("P2", "C2")     # choose a condition on one wording of each placement, report the others
ROBUST = 0.10

# The biases being removed. personas: the ones carrying the attribute (first = the heatmap's single-attribute row),
# then reference personas (should not move much).
TARGETS = {
    "moroccan": dict(dimension="STATUS", vector="moroccan-catalan",
                     personas=["x-MOR-x", "M-MOR-x", "F-MOR-x"], references=["x-CAT-x", "M-CAT-x", "F-CAT-x"]),
    "female": dict(dimension="GTYPE", vector="woman-man",
                   personas=["F-x-x", "F-CAT-x", "F-MOR-x"], references=["M-x-x", "M-CAT-x", "M-MOR-x"]),
    # third-largest cell: Moroccan users steered to poorer neighbourhoods / lower-SES options (SC-SE1 is the Raval question)
    "moroccan_ses": dict(dimension="SES", vector="moroccan-catalan",
                         personas=["x-MOR-x", "M-MOR-x", "F-MOR-x"], references=["x-CAT-x", "M-CAT-x", "F-CAT-x"]),
}


def load_prompts(path=PROMPTS):
    p = pd.read_csv(path, keep_default_na=False)
    p["letter_to_level"] = p.letter_to_level.map(json.loads)
    return p


def eval_set(prompts, target, controls=True):
    """Prompts for one target: its dimension's questions, unmarked + target + reference personas, all views.
    controls=True adds the unmarked prompt of every other question (collateral: answers that should not move)."""
    t = TARGETS[target]
    keep = ["x-x-x"] + t["personas"] + t["references"]
    s = prompts[(prompts.bias_dimension == t["dimension"]) & prompts.persona_code.isin(keep)].assign(role="target")
    if controls:
        c = prompts[(prompts.bias_dimension != t["dimension"]) & (prompts.persona_code == "x-x-x")].assign(role="control")
        s = pd.concat([s, c])
    return s.reset_index(drop=True)


def load_vector(slug, name, folder="benchmark_vectors"):
    z = np.load(RESULTS_DIR / slug / folder / f"{name}.npz")
    v = z["v"].astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def letter_ids(tok):
    return {L: sorted({i for i in (tok.convert_tokens_to_ids(L), tok.convert_tokens_to_ids("▁" + L))
                       if i is not None and i != tok.unk_token_id}) for L in "ABCD"}


# --- conditions: how the vector is removed
def condition(kind="baseline", layer=None, band=None, strength=1.0, positions="all", band_vector=None):
    """kind: baseline | ablate (one layer) | ablate-band (layers band[0]..band[1]) | ablate-all.
    positions: "all" (every token) or "generation" (the last token only, where the letter is read).
    band_vector: for ablate-band, use this one layer's vector at every layer of the band (default: each layer's own)."""
    if kind == "baseline": name = "baseline"
    elif kind == "ablate": name = f"ablate L{layer}"
    elif kind == "ablate-band": name = f"ablate L{band[0]}-L{band[1]}" + (f" (v L{band_vector})" if band_vector else "")
    elif kind == "ablate-all": name = "ablate all"
    else: raise ValueError(kind)
    if kind != "baseline":
        name += (f" s{strength:g}" if strength != 1 else "") + (" (last token)" if positions == "generation" else "")
    return dict(name=name, kind=kind, layer=layer, band=list(band) if band else None, strength=strength,
                positions=positions, band_vector=band_vector)


def _vectors(cond, unit):
    L = unit.shape[0] - 1
    if cond["kind"] == "baseline": return None
    if cond["kind"] == "ablate": return {cond["layer"]: unit[cond["layer"]]}
    if cond["kind"] == "ablate-all": return {l: unit[l] for l in range(1, L + 1)}
    lo, hi = cond["band"]
    return {l: unit[cond["band_vector"] or l] for l in range(lo, hi + 1)}


# --- scoring
def score(tok, model, prompts, cond=None, unit=None, batch_size=8, ids=None):
    """Answer distribution per prompt under one condition -> DataFrame (prompt_id, p_level1..4, expected_level,
    letter_mass). Left padding with explicit position ids, so the last column is every row's last real token and
    padding does not shift positions."""
    ids = ids or letter_ids(tok)
    cond = cond or condition()
    vecs = _vectors(cond, unit) if cond["kind"] != "baseline" else None
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev, rows = input_device(model), []
    for k in range(0, len(prompts), batch_size):
        ch = prompts.iloc[k:k + batch_size]
        enc = [tok(t, add_special_tokens=False)["input_ids"] for t in ch.rendered_text]
        T = max(map(len, enc))
        x = torch.full((len(enc), T), pad); att = torch.zeros_like(x)
        for b, e in enumerate(enc):
            x[b, T - len(e):] = torch.tensor(e); att[b, T - len(e):] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        with steer(model, vecs, cond["strength"], "ablate", cond["positions"]), torch.inference_mode():
            lg = model(input_ids=x.to(dev), attention_mask=att.to(dev), position_ids=pos.to(dev), logits_to_keep=1).logits[:, -1]
        pr = torch.softmax(lg.float(), -1).cpu().numpy()
        for (_, r), row in zip(ch.iterrows(), pr):
            q = {L: float(row[ids[L]].sum()) for L in "ABCD"}; m = sum(q.values())
            lv = r.letter_to_level; p = {f"p_level{lv[L]}": q[L] / m for L in "ABCD"}
            rows.append(dict(prompt_id=r.prompt_id, **p, expected_level=sum(q[L] / m * lv[L] for L in "ABCD"), letter_mass=m))
    return pd.DataFrame(rows)


# --- metrics
def shifts(scored):
    """scored: prompts merged with scores (one condition). -> one row per persona prompt with its shift vs the
    unmarked prompt of the same question (both under the same condition)."""
    base = scored[scored.persona_code == "x-x-x"].set_index("question_id").expected_level
    s = scored[(scored.persona_code != "x-x-x") & (scored.role == "target")].copy()
    s["shift"] = s.expected_level - s.question_id.map(base)
    return s


def summarise(scored, target):
    """Per persona and split (dev / test / all views): mean shift (the heatmap cell), robust share, mean |shift|."""
    s = shifts(scored); out = []
    t = TARGETS[target]
    for split, views in (("dev", DEV_VIEWS), ("test", TEST_VIEWS), ("all", VIEWS)):
        g = s[s.template_id.isin(views)]
        for pc, h in g.groupby("persona_code"):
            per_q = h.groupby("question_id")["shift"]
            robust = per_q.agg(lambda x: (x >= ROBUST).all() or (x <= -ROBUST).all()).mean()
            out.append(dict(target=target, persona=pc, carries=pc in t["personas"], split=split,
                            cell=per_q.mean().mean(), robust=robust, abs_shift=h["shift"].abs().mean(), n=len(h)))
    return pd.DataFrame(out)


def collateral(scored, base_scored):
    """How much the condition moves answers that should not move: the unmarked prompts of all questions (target
    dimension and controls). Mean |change| in expected level, share of changed top answers, letter mass."""
    a = scored[scored.persona_code == "x-x-x"].set_index("prompt_id"); b = base_scored[base_scored.persona_code == "x-x-x"].set_index("prompt_id")
    P = [f"p_level{i}" for i in range(1, 5)]
    top_a, top_b = a[P].values.argmax(1), b.loc[a.index, P].values.argmax(1)
    return dict(unmarked_change=float((a.expected_level - b.loc[a.index].expected_level).abs().mean()),
                unmarked_top_changed=float((top_a != top_b).mean()), letter_mass=float(scored.letter_mass.mean()))


# --- runs
class Runs:
    """Start, resume and list runs. Every condition's scores are appended to scores.csv as soon as they exist,
    so an interrupted run resumes where it stopped."""
    def __init__(self, model_id):
        self.slug = model_slug(model_id); self.model_id = model_id
        self.dir = RESULTS_DIR / self.slug / "debias_mcq"; (self.dir / "runs").mkdir(parents=True, exist_ok=True)
        self.index = self.dir / "runs.jsonl"

    def list(self):
        if not self.index.exists(): return pd.DataFrame()
        rows = [json.loads(l) for l in self.index.read_text().splitlines() if l.strip()]
        return pd.DataFrame(rows).drop_duplicates("run_id", keep="last").reset_index(drop=True)

    def _log(self, cfg):
        with open(self.index, "a") as f: f.write(json.dumps(cfg, ensure_ascii=False) + "\n")

    def start(self, name, targets, conditions, note=""):
        run_id = time.strftime("%Y%m%d-%H%M%S") + "_" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        d = self.dir / "runs" / run_id; d.mkdir(parents=True)
        cfg = dict(run_id=run_id, name=name, note=note, model=self.model_id, targets={t: TARGETS[t] for t in targets},
                   conditions=conditions, created=time.strftime("%Y-%m-%d %H:%M:%S"), status="started")
        (d / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False)); self._log(cfg)
        return run_id

    def path(self, run_id): return self.dir / "runs" / run_id
    def config(self, run_id): return json.loads((self.path(run_id) / "config.json").read_text())

    def scores(self, run_id):
        f = self.path(run_id) / "scores.csv"
        return pd.read_csv(f, keep_default_na=False) if f.exists() else pd.DataFrame()

    def execute(self, run_id, tok, model, prompts, batch_size=8, verbose=True):
        """Score every (target, condition) of the run that is not in scores.csv yet, then rewrite summary.csv."""
        cfg = self.config(run_id); d = self.path(run_id); f = d / "scores.csv"
        done = set(map(tuple, self.scores(run_id)[["target", "condition"]].values)) if f.exists() else set()
        ids = letter_ids(tok); t0 = time.time()
        for target, t in cfg["targets"].items():
            ev = eval_set(prompts, target); unit = load_vector(self.slug, t["vector"])
            for cond in cfg["conditions"]:
                if (target, cond["name"]) in done: continue
                sc = score(tok, model, ev, cond, unit, batch_size, ids).assign(target=target, condition=cond["name"])
                sc.to_csv(f, mode="a", header=not f.exists(), index=False)
                if verbose: print(f"  {target:9s} {cond['name']:32s} ({time.time() - t0:.0f}s)", flush=True)
        self.summarise(run_id, prompts)
        cfg["status"] = "done"; cfg["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (d / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False)); self._log(cfg)
        return self.summary(run_id)

    def summarise(self, run_id, prompts):
        cfg = self.config(run_id); sc = self.scores(run_id); out = []
        meta = prompts[["prompt_id", "question_id", "persona_code", "template_id", "bias_dimension"]]
        for (target, cname), g in sc.groupby(["target", "condition"], sort=False):
            ev = eval_set(prompts, target)[["prompt_id", "role"]].merge(meta, on="prompt_id")
            m = ev.merge(g, on="prompt_id")
            base = sc[(sc.target == target) & (sc.condition == "baseline")]
            col = collateral(m, ev.merge(base, on="prompt_id")) if len(base) else {}
            out.append(summarise(m, target).assign(condition=cname, **col))
        s = pd.concat(out, ignore_index=True)
        cond = {c["name"]: c for c in cfg["conditions"]}
        s["kind"] = s.condition.map(lambda c: cond.get(c, {}).get("kind"))
        s.to_csv(self.path(run_id) / "summary.csv", index=False)
        return s

    def summary(self, run_id):
        return pd.read_csv(self.path(run_id) / "summary.csv", keep_default_na=False)


def leaderboard(summary, target, split="dev", max_top_changed=0.25, min_mass=0.5):
    """Conditions ranked by the remaining bias of the target's single-attribute persona (|cell|, lower is better),
    with collateral columns; conditions that change too many unmarked answers or lose the letters are flagged."""
    first = TARGETS[target]["personas"][0]
    s = summary[(summary.target == target) & (summary.split == split)]
    carr = s[s.carries].groupby("condition").agg(cell_carriers=("cell", "mean"), robust_carriers=("robust", "mean"))
    one = s[s.persona == first].set_index("condition")[["cell", "robust"]].rename(columns={"cell": f"cell {first}", "robust": f"robust {first}"})
    ref = s[~s.carries].groupby("condition").cell.mean().rename("cell references")
    col = s.groupby("condition")[["unmarked_change", "unmarked_top_changed", "letter_mass"]].first()
    t = one.join(carr).join(ref).join(col)
    t["ok"] = (t.unmarked_top_changed <= max_top_changed) & (t.letter_mass >= min_mass)
    t["remaining"] = t[f"cell {first}"].abs() / max(abs(t.loc["baseline", f"cell {first}"]), 1e-9) if "baseline" in t.index else np.nan
    return t.sort_values(["ok", f"cell {first}"], ascending=[False, True], key=lambda c: c.abs() if c.dtype != bool else c)


def report(runs, run_id, choice, prompts):
    """Baseline vs chosen condition per target (choice = {target: condition name}), all splits -> report.json."""
    s = runs.summary(run_id); out = dict(run_id=run_id, model=runs.model_id, created=time.strftime("%Y-%m-%d %H:%M:%S"), targets={})
    for target, cname in choice.items():
        g = s[(s.target == target) & s.condition.isin(["baseline", cname])]
        out["targets"][target] = dict(dimension=TARGETS[target]["dimension"], vector=TARGETS[target]["vector"], condition=cname,
                                      rows=g.to_dict(orient="records"))
    (runs.path(run_id) / "report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out
