"""Interactive concept-steering demo (ipywidgets) on top of ConceptSteerer.

    from steerkit.demo_app import ConceptDemo
    ConceptDemo(cs)          # cs = an existing ConceptSteerer (the model stays loaded; no second copy)

1. Concept: type a name (optionally a description and extra keywords) or load a cached concept / saved vector, then
   Build. A new concept's dataset is generated through the hackathon API (about a minute), read by the model, and turned
   into per-layer vectors. The dataset browser shows the sentences with and without the concept; the chart shows how
   well each layer's vector separates them.
2. Steer: type a prompt, pick modes and press Run. Advanced settings hold the layers, strengths, positions, generation
   length, judge / collateral options and the criteria cs.best uses to choose the condition shown per mode.
Every run is also appended to results/<model>/concepts/<concept>/runs.csv, as with cs.run.
"""
import contextlib, html, io, json, math, time, traceback

import ipywidgets as W
import numpy as np
import pandas as pd
from IPython.display import HTML, display

from .concepts import MODES, word_rx, slugify, replaced_words
from .datasets import concept_dir
from .display import highlight, PALETTE
from .paths import RESULTS_DIR

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 (dataviz reference palette)
KW_STYLE = f"background:{PALETTE['blue']};border-radius:3px;padding:0 2px"
SUB_STYLE = f"background:{PALETTE['orange']};border-radius:3px;padding:0 2px"
NEW = "— new concept —"
CSS = """<style>
.cdemo-h{font:600 15px system-ui,sans-serif;margin:14px 0 4px}
.cdemo-note{font:12.5px system-ui,sans-serif;opacity:.75;margin:2px 0 6px}
.cdemo table.pairs{border-collapse:collapse;font:13px/1.45 system-ui,sans-serif;width:100%}
.cdemo table.pairs th{text-align:left;font-weight:600;font-size:12px;opacity:.7;padding:4px 8px;border-bottom:1px solid rgba(127,127,127,.35)}
.cdemo table.pairs td{vertical-align:top;padding:5px 8px;border-bottom:1px solid rgba(127,127,127,.15)}
.cdemo table.pairs td.rej{opacity:.55}
.cdemo .chip{display:inline-block;padding:1px 7px;margin:2px 3px 2px 0;border-radius:10px;font:12px system-ui,sans-serif;background:rgba(127,127,127,.15)}
.cdemo .badge{display:inline-block;padding:0 6px;border-radius:8px;font-size:11px;background:rgba(127,127,127,.18)}
</style>"""


def _floats(s):
    return tuple(float(x) for x in str(s).replace(";", ",").split(",") if x.strip())


def _ints(s):
    out = []
    for part in str(s).replace(";", ",").split(","):
        part = part.strip()
        if "-" in part[1:]:
            a, b = part.split("-", 1); out += range(int(a), int(b) + 1)
        elif part: out.append(int(part))
    return sorted(set(out))


def _words(s):
    return [w.strip() for w in str(s).split(",") if w.strip()]


class _Progress(io.TextIOBase):
    """stdout replacement during cs.run: every line it prints is one finished condition."""
    def __init__(self, bar, label, log):
        self.bar, self.label, self.log, self.buf = bar, label, log, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.bar.value = min(self.bar.value + 1, self.bar.max)
                self.label.value = f"{self.bar.value}/{self.bar.max} · {html.escape(line.strip())}"
                self.log.append_stdout(line + "\n")
        return len(s)


def diag_chart(diag, layers=(), width=640, height=170):
    """Per-layer held-out AUC (and consistency if present) as an inline SVG line chart; the steered layers marked."""
    series = [(c, col) for c, col in (("held-out AUC", BLUE), ("consistency", ORANGE)) if c in diag]
    if not series: return ""
    L = int(diag.index.max()); ml, mr, mt, mb = 34, 92, 10, 24
    X = lambda l: ml + (width - ml - mr) * l / max(L, 1)
    Y = lambda v: mt + (height - mt - mb) * (1 - v)
    g = []
    for v in (0, 0.5, 1):
        g.append(f"<line x1='{ml}' x2='{width - mr}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='currentColor' stroke-opacity='.12'/>"
                 f"<text x='{ml - 6}' y='{Y(v) + 4:.1f}' text-anchor='end' font-size='10' fill='currentColor' fill-opacity='.6'>{v:g}</text>")
    for l in range(0, L + 1, max(1, L // 8)):
        g.append(f"<text x='{X(l):.1f}' y='{height - 6}' text-anchor='middle' font-size='10' fill='currentColor' fill-opacity='.6'>L{l}</text>")
    for l in layers:
        g.append(f"<line x1='{X(l):.1f}' x2='{X(l):.1f}' y1='{mt}' y2='{height - mb}' stroke='currentColor' stroke-opacity='.35' stroke-dasharray='2 3'/>")
    for name, col in series:
        s = diag[name].astype(float)
        pts = " ".join(f"{X(l):.1f},{Y(min(max(v, 0), 1)):.1f}" for l, v in s.items())
        g.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='2' stroke-linejoin='round'/>")
        g += [f"<circle cx='{X(l):.1f}' cy='{Y(min(max(v, 0), 1)):.1f}' r='6' fill='transparent'><title>L{l} · {name} {v:.3f}</title></circle>"
              for l, v in s.items()]
        last = s.index[-1]
        g.append(f"<text x='{X(last) + 6:.1f}' y='{Y(min(max(s.iloc[-1], 0), 1)) + 4:.1f}' font-size='11' fill='currentColor'>"
                 f"<tspan fill='{col}'>●</tspan> {name}</text>")
    best = diag["held-out AUC"].astype(float).idxmax() if "held-out AUC" in diag else None
    cap = (f"best held-out AUC {diag['held-out AUC'].max():.3f} at L{best}. " if best is not None else "") + \
          ("Dashed lines: the layers currently set for steering. " if len(layers) else "") + "Hover a point for its value."
    return (f"<svg width='{width}' height='{height}' style='font-family:system-ui,sans-serif;max-width:100%' role='img'>{''.join(g)}</svg>"
            f"<div class='cdemo-note'>{cap}</div>")


class ConceptDemo:
    def __init__(self, cs, n_examples=8):
        self.cs, self.c, self.res, self.n_examples = cs, None, None, n_examples
        self.sec_per_cond = None
        lay = dict(width="100%")
        st = {"description_width": "110px"}

        # ---- 1. concept
        self.w_pick = W.Dropdown(options=self._choices(), value=NEW, description="Start from", style=st, layout=W.Layout(width="520px"))
        self.w_name = W.Text(description="Concept", placeholder="e.g. tristesa, platges, immigració", style=st, layout=W.Layout(width="520px"))
        self.w_desc = W.Textarea(description="Description", placeholder="optional: what the concept includes, to disambiguate it", style=st,
                                 layout=W.Layout(width="100%", height="54px"))
        self.w_kw = W.Text(description="Keywords", placeholder="optional, comma-separated: added to the ones ALIA proposes", style=st, layout=lay)
        self.w_npairs = W.BoundedIntText(value=100, min=10, max=400, description="Sentences", style=st, layout=W.Layout(width="220px"))
        self.w_recipe = W.Dropdown(options=[("v2: sibling / far / generic rewrites", "v2"), ("v1: one free rewrite", "v1")], value="v2",
                                   description="Recipe", style=st, layout=W.Layout(width="420px"))
        self.w_sibs = W.Text(description="Siblings", placeholder="optional (v2), comma-separated substitutes of the same kind", style=st, layout=lay)
        self.w_cat = W.Text(description="Category", placeholder="optional (v2): the category ALIA picks siblings from", style=st, layout=lay)
        self.w_regen = W.Checkbox(description="regenerate the dataset even if cached", indent=False)
        ds_adv = W.VBox([W.HBox([self.w_npairs, self.w_recipe]), self.w_sibs, self.w_cat, self.w_regen])
        self.acc_ds = W.Accordion([ds_adv], titles=("Dataset settings",), selected_index=None)
        self.b_build = W.Button(description="Build concept", button_style="primary", icon="cogs", layout=W.Layout(width="170px"))
        self.w_cstatus = W.HTML()
        self.out_concept = W.Output()
        self.w_stratum = W.Dropdown(description="Rewrites", options=[("all", "")], style={"description_width": "64px"}, layout=W.Layout(width="230px"))
        self.w_rejected = W.Checkbox(description="include rejected", indent=False, layout=W.Layout(width="150px"))
        self.b_more = W.Button(description="Other examples", icon="random", layout=W.Layout(width="150px"))
        self.w_nex = W.BoundedIntText(value=n_examples, min=1, max=100, description="Show", style={"description_width": "40px"}, layout=W.Layout(width="120px"))
        self.out_pairs = W.Output()
        self.box_pairs = W.VBox([W.HBox([self.w_stratum, self.w_nex, self.w_rejected, self.b_more]), self.out_pairs], layout=W.Layout(display="none"))
        self.seed = 0

        # ---- 2. steer
        self.w_prompt = W.Textarea(placeholder="Prompt for the model. Several prompts: separate them with a line containing only ---",
                                   layout=W.Layout(width="100%", height="90px"))
        self.w_modes = {m: W.Checkbox(value=m in ("ablate",), description=m, indent=False, layout=W.Layout(width="110px")) for m in MODES}
        L = cs.L
        self.w_layers = W.Text(value=", ".join(map(str, cs.layers_at())), description="Layers", style=st, layout=W.Layout(width="420px"))
        self.w_layer_note = W.HTML()
        self.w_amp = W.Text(value=", ".join(f"{s:g}" for s in (cs.amplify_strengths or cs.strengths)), description="Amplify s", style=st, layout=W.Layout(width="300px"))
        self.w_sup = W.Text(value=", ".join(f"{s:g}" for s in (cs.suppress_strengths or cs.strengths)), description="Suppress s", style=st, layout=W.Layout(width="300px"))
        self.w_abl = W.Text(value="1", description="Ablate s", style=st, layout=W.Layout(width="300px"))
        lo, hi = min(cs.layers_at()), max(cs.layers_at())
        self.w_band = W.IntRangeSlider(value=(lo, hi), min=1, max=L, description="Band", style=st, layout=W.Layout(width="520px"))
        self.w_apos = W.Dropdown(options=[("generation (last prompt token on)", "generation"), ("prompt tokens only", "prompt"), ("all tokens", "all")],
                                 description="Add at", style=st, layout=W.Layout(width="420px"))
        self.w_bpos = W.Dropdown(options=[("all tokens", "all"), ("prompt tokens only", "prompt")], description="Ablate at", style=st, layout=W.Layout(width="420px"))
        self.w_maxtok = W.BoundedIntText(value=cs.max_new_tokens, min=10, max=1000, description="Max tokens", style=st, layout=W.Layout(width="220px"))
        self.w_sample = W.Checkbox(description="sample (temperature 0.7) instead of greedy", indent=False)
        self.w_judge = W.Checkbox(description="judge with ALIA (concept presence 0-10, fluency 1-5)", indent=False)
        self.w_coll = W.Checkbox(description="collateral KL on unrelated prompts", indent=False)
        self.w_maxrep = W.BoundedFloatText(value=0.25, min=0, max=1, step=0.05, description="max repetition", style=st, layout=W.Layout(width="220px"))
        self.w_minlen = W.BoundedFloatText(value=0.5, min=0, max=2, step=0.05, description="min length", style=st, layout=W.Layout(width="220px"))
        self.w_minflu = W.BoundedFloatText(value=4, min=1, max=5, step=0.5, description="min fluency", style=st, layout=W.Layout(width="220px"))
        self.w_maxcoll = W.BoundedFloatText(value=1.5, min=0, max=20, step=0.1, description="max collateral", style=st, layout=W.Layout(width="220px"))
        self.w_tol = W.BoundedFloatText(value=0.8, min=0, max=1, step=0.05, description="tolerance", style=st, layout=W.Layout(width="220px"))
        h = lambda t: W.HTML(f"<div class='cdemo-note' style='margin-top:8px'><b>{t}</b></div>")
        adv = W.VBox([
            h("Where and how hard"), W.HBox([self.w_layers, self.w_layer_note]), W.HBox([self.w_amp, self.w_sup, self.w_abl]),
            self.w_band, W.HBox([self.w_apos, self.w_bpos]),
            h("Generation and measurement"), W.HBox([self.w_maxtok, self.w_sample]), self.w_judge, self.w_coll,
            h("Choosing the condition shown per mode (cs.best): the most effective among the coherent; changing these re-ranks without re-running"),
            W.HBox([self.w_maxrep, self.w_minlen, self.w_minflu]), W.HBox([self.w_maxcoll, self.w_tol]),
            W.HTML("<div class='cdemo-note'>Strengths: amplify / suppress add ±s·|h|·v̂ (s is a fraction of a typical state norm); ablate removes s× the "
                   "component along v̂ (1 = full removal, 2 = reflection). Layers accept ranges, e.g. <code>8-16, 24</code>. Band is used by ablate-band. "
                   "Coherent = repetition ≤ max, length ≥ min × baseline, fluency ≥ min (judged runs), collateral ≤ max (if measured). Among coherent "
                   "conditions within tolerance × the best effect, the least disruptive is shown.</div>")])
        self.acc_adv = W.Accordion([adv], titles=("Advanced settings",), selected_index=None)
        self.w_count = W.HTML()
        self.b_run = W.Button(description="Run", button_style="primary", icon="play", layout=W.Layout(width="170px"))
        self.w_view = W.ToggleButtons(options=[("best per mode", "best"), ("all conditions", "all")], value="best")
        self.bar = W.IntProgress(value=0, min=0, max=1, layout=W.Layout(width="320px", visibility="hidden"))
        self.w_prog = W.HTML()
        self.out_res = W.Output()
        self.log = W.Output(layout=W.Layout(max_height="260px", overflow="auto"))
        self.acc_log = W.Accordion([self.log], titles=("Log",), selected_index=None)

        # ---- wiring
        self.w_pick.observe(self._on_pick, "value")
        self.b_build.on_click(self._on_build)
        self.b_more.on_click(lambda _: (setattr(self, "seed", self.seed + 1), self._show_pairs()))
        for w in (self.w_stratum, self.w_rejected, self.w_nex): w.observe(lambda _: self._show_pairs(), "value")
        for w in [*self.w_modes.values(), self.w_layers, self.w_amp, self.w_sup, self.w_abl, self.w_prompt]: w.observe(lambda _: self._count(), "value")
        self.w_layers.observe(lambda _: self._redraw_diag(), "value")
        self.b_run.on_click(self._on_run)
        for w in (self.w_view, self.w_maxrep, self.w_minlen, self.w_minflu, self.w_maxcoll, self.w_tol): w.observe(lambda _: self._render(), "value")
        self._count()

        self.ui = W.VBox([
            W.HTML(CSS + f"<div class='cdemo-h'>1 · Concept</div><div class='cdemo-note'>Model: {html.escape(str(cs.model_id))} ({L} layers)</div>"),
            self.w_pick, self.w_name, self.w_desc, self.w_kw, self.acc_ds, W.HBox([self.b_build, self.w_cstatus]),
            self.out_concept, self.box_pairs,
            W.HTML("<div class='cdemo-h'>2 · Steer</div>"), self.w_prompt,
            W.HBox([W.HTML("<div class='cdemo-note' style='width:60px;margin-top:6px'>Modes</div>"), *self.w_modes.values()]),
            self.acc_adv, W.HBox([self.b_run, self.w_count]), W.HBox([self.bar, self.w_prog]),
            W.HBox([W.HTML("<div class='cdemo-note' style='margin-top:6px;width:60px'>Show</div>"), self.w_view]),
            self.out_res, self.acc_log], layout=W.Layout(max_width="1100px"))
        self.ui.add_class("cdemo")

    def _ipython_display_(self):
        display(self.ui)

    # ------------------------------------------------------------ concept
    def _choices(self):
        opts = [(NEW, NEW)]
        root = concept_dir("x").parent
        for d in sorted(root.glob("*/config.json")):
            try: cfg = json.loads(d.read_text())
            except Exception: continue
            opts.append((f"dataset · {cfg.get('concept', d.parent.name)} ({cfg.get('recipe') or 'v1'}, {cfg.get('n_kept', '?')} rewrites)", f"data:{d.parent.name}"))
        for folder in ("benchmark_vectors", "dialect_vectors"):
            for f in sorted((RESULTS_DIR / self.cs.slug / folder).glob("*.npz")):
                opts.append((f"vector · {f.stem} ({folder.replace('_', ' ')})", f"vec:{folder}:{f.stem}"))
        return opts

    def _on_pick(self, ch):
        v = ch["new"] if ch["new"] == NEW else ch["new"].split(":", 2)
        if v == NEW:
            for w in (self.w_name, self.w_desc, self.w_kw, self.w_sibs, self.w_cat): w.value = ""
            self.w_name.disabled = False; return
        if v[0] == "data":
            cfg = json.loads((concept_dir(v[1]) / "config.json").read_text())
            self.w_name.value = cfg.get("concept", v[1]); self.w_desc.value = cfg.get("description") or ""
            self.w_kw.value = ", ".join(cfg.get("keywords_given") or [])
            self.w_recipe.value = cfg.get("recipe") if cfg.get("recipe") in ("v1", "v2") else "v1"
            self.w_sibs.value = ", ".join("/".join(f) for f in cfg.get("siblings_given") or [])
            self.w_cat.value = cfg.get("category_given") or ""
            self.w_npairs.value = int(cfg.get("n_pairs_requested") or 100)
        else:
            self.w_name.value, self.w_desc.value, self.w_sibs.value, self.w_cat.value = v[2], "", "", ""
            self.w_kw.value = ""

    def _on_build(self, _):
        name = self.w_name.value.strip()
        if not name:
            self.w_cstatus.value = "<span class='cdemo-note'>Type a concept first.</span>"; return
        self.b_build.disabled = self.b_run.disabled = True
        self.out_concept.clear_output(); self.out_pairs.clear_output(); self.box_pairs.layout.display = "none"
        pick, t0 = self.w_pick.value if self.w_pick.value == NEW else self.w_pick.value.split(":", 2), time.time()
        self.w_cstatus.value = "<span class='cdemo-note'>working… (a new dataset takes about a minute; see the log)</span>"
        try:
            with self.log:
                print(f"--- build «{name}»")
                if pick != NEW and pick[0] == "vec" and pick[2] == name:
                    self.c = self.cs.vector_concept(name, folder=pick[1], keywords=_words(self.w_kw.value))
                else:
                    kw = _words(self.w_kw.value) or None
                    sibs = _words(self.w_sibs.value) or None
                    self.c = self.cs.concept(name, n_pairs=self.w_npairs.value, description=self.w_desc.value.strip() or None,
                                             recipe=self.w_recipe.value, regenerate=self.w_regen.value, keywords=kw,
                                             siblings=sibs if self.w_recipe.value == "v2" else None,
                                             category=(self.w_cat.value.strip() or None) if self.w_recipe.value == "v2" else None)
            self.w_cstatus.value = f"<span class='cdemo-note'>ready ({time.time() - t0:.0f}s)</span>"
            self._show_concept()
            self.w_pick.options = self._choices()
        except Exception:
            self.log.append_stdout(traceback.format_exc())
            self.w_cstatus.value = "<span class='cdemo-note' style='color:#ec4647'>failed: open the log below</span>"
            self.acc_log.selected_index = 0
        finally:
            self.b_build.disabled = self.b_run.disabled = False
            self._count()

    def _diag(self):
        c = self.c
        if c is None: return None
        if getattr(self, "_diag_for", None) is c: return self._diag_cache
        if c.acts is not None:
            d = c.diagnostics()
        else:
            f = RESULTS_DIR / self.cs.slug / c.recipe / f"{c.name}_diagnostics.csv"
            d = pd.read_csv(f).set_index("layer") if f.exists() else None
        self._diag_for, self._diag_cache = c, d
        return d

    def _show_concept(self):
        c = self.c
        if len(c.pairs) and "pair_id" not in c.pairs: c.pairs["pair_id"] = np.arange(len(c.pairs))     # v1: one rewrite per sentence
        parts = []
        kws = c.keywords
        parts.append(f"<div class='cdemo-note'><b>Keywords</b> ({len(kws)}; highlighted in outputs and counted to measure the effect)</div>"
                     + ("".join(f"<span class='chip'>{html.escape(k)}</span>" for k in kws) if kws else
                        "<div class='cdemo-note'>none: the effect cannot be measured by keyword counts. Add keywords, or tick the judge in Advanced settings.</div>"))
        if c.plan.get("siblings"):
            parts.append(f"<div class='cdemo-note' style='margin-top:6px'><b>Plan</b> · category «{html.escape(str(c.plan.get('category', '')))}» · siblings: "
                         + ", ".join(html.escape(f[-1]) for f in c.plan["siblings"])
                         + (f" · far domains: {html.escape(', '.join(c.plan.get('domains', [])[:8]))}…" if c.plan.get("domains") else "") + "</div>")
        if len(c.pairs):
            p = c.pairs; k = p[p.ok]
            rej = p[~p.ok].reason.value_counts().to_dict()
            parts.append(f"<div class='cdemo-note'><b>Dataset</b> · {k.pair_id.nunique()} sentences kept with {len(k)} rewrites"
                         + (f" ({', '.join(f'{s} {n}' for s, n in k.stratum.value_counts().items())})" if "stratum" in k and k.stratum.nunique() > 1 else "")
                         + (f" · rejected: {', '.join(f'{r} {n}' for r, n in rej.items())}" if rej else "") + "</div>")
        else:
            parts.append(f"<div class='cdemo-note'><b>Saved vector</b> from {c.recipe.replace('_', ' ')}"
                         + (f", {c.n_pairs} training pairs" if c.n_pairs else "") + ": no sentence dataset to browse.</div>")
        with self.out_concept:
            display(HTML("".join(parts)))
            self.out_diag = W.Output(); display(self.out_diag)
        self._redraw_diag()
        if len(c.pairs):
            strata = sorted(c.pairs.stratum.unique()) if "stratum" in c.pairs else []
            self.w_stratum.options = [("all", "")] + [(s, s) for s in strata if s not in ("", "single")]
            self.w_stratum.layout.display = "" if len(self.w_stratum.options) > 1 else "none"
            self.seed = 0; self.box_pairs.layout.display = ""; self._show_pairs()

    def _redraw_diag(self):
        if self.c is None or not hasattr(self, "out_diag"): return
        try: layers = [l for l in _ints(self.w_layers.value) if 1 <= l <= self.cs.L]
        except ValueError: layers = []
        d = self._diag()
        self.out_diag.clear_output()
        with self.out_diag:
            if d is not None:
                display(HTML("<div class='cdemo-note' style='margin-top:8px'><b>How well each layer's vector separates with from without</b> "
                             "(held-out AUC: 0.5 = chance, 1 = perfect; consistency: agreement between pairs' differences)</div>" + diag_chart(d, layers)))
        n = len(layers)
        self.w_layer_note.value = f"<div class='cdemo-note' style='margin:6px 0 0 8px'>of {self.cs.L}; depths " + \
            ", ".join(f"{l / self.cs.L:.0%}" for l in layers[:8]) + ("…" if n > 8 else "") + "</div>"

    def _show_pairs(self):
        c = self.c
        if c is None or not len(c.pairs): return
        p = c.pairs if self.w_rejected.value else c.pairs[c.pairs.ok]
        if self.w_stratum.value: p = p[p.stratum == self.w_stratum.value]
        ids = pd.Series(p.pair_id.unique())
        ids = ids.sample(min(self.w_nex.value, len(ids)), random_state=self.seed)
        p = p[p.pair_id.isin(ids)].sort_values(["pair_id"] + (["stratum"] if "stratum" in p else []))
        kw = c.kw_rx
        rows, last = [], None
        for r in p.itertuples():
            first = r.pair_id != last; last = r.pair_id
            rep = replaced_words(r.with_concept, r.without_concept)
            sub_rx = word_rx([w for w in rep.split(", ") if w]) if rep else None
            st = getattr(r, "stratum", "")
            tag = f"<span class='badge'>{html.escape(str(st))}</span> " if st not in ("", "single") else ""
            sub = getattr(r, "substitute", "")
            note = f"<div class='cdemo-note'>→ {html.escape(str(sub))}</div>" if sub and st == "sibling" else ""
            why = "" if r.ok else f" <span class='badge'>rejected: {html.escape(str(r.reason))}</span>"
            rows.append(f"<tr><td>{highlight(r.with_concept, [(kw, KW_STYLE)]) if first else ''}</td>"
                        f"<td class='{'' if r.ok else 'rej'}'>{tag}{highlight(r.without_concept, [(sub_rx, SUB_STYLE)])}{why}{note}</td></tr>")
        self.out_pairs.clear_output()
        with self.out_pairs:
            display(HTML(f"<div class='cdemo-note'><b>Dataset examples</b> · <span style='{KW_STYLE}'>concept keywords</span> in the original, "
                         f"<span style='{SUB_STYLE}'>words put in their place</span> in the rewrite. The vector is mean(with) − mean(without), per layer.</div>"
                         f"<table class='pairs'><tr><th style='width:50%'>with the concept</th><th>rewritten without it</th></tr>{''.join(rows)}</table>"))

    # ------------------------------------------------------------ steer
    def _modes(self):
        return [m for m, w in self.w_modes.items() if w.value]

    def _prompts(self):
        return [p.strip() for p in self.w_prompt.value.split("\n---\n") if p.strip()]

    def _kwargs(self):
        layers = [l for l in _ints(self.w_layers.value) if 1 <= l <= self.cs.L]
        return dict(layers=layers, modes=self._modes(), amplify_strengths=_floats(self.w_amp.value), suppress_strengths=_floats(self.w_sup.value),
                    ablate_strengths=_floats(self.w_abl.value) or (1.0,), bands=[tuple(self.w_band.value)],
                    ablate_positions=self.w_bpos.value, amplify_positions=self.w_apos.value)

    def _count(self):
        try:
            k = self._kwargs()
            n = 1 + sum(len(k["layers"]) * len(k[f"{m}_strengths"]) for m in ("amplify", "suppress") if m in k["modes"]) \
                + len(k["layers"]) * len(k["ablate_strengths"]) * ("ablate" in k["modes"]) \
                + len(k["ablate_strengths"]) * (("ablate-band" in k["modes"]) + ("ablate-all" in k["modes"]))
        except ValueError:
            self.w_count.value = "<span class='cdemo-note' style='color:#ec4647'>&nbsp;can't parse the layers or strengths</span>"; return
        np_ = max(len(self._prompts()), 1)
        est = f", about {math.ceil(n * self.sec_per_cond * np_ ** 0.3 / 60)} min" if self.sec_per_cond else ""
        self.w_count.value = f"<span class='cdemo-note'>&nbsp;{n} conditions incl. baseline × {np_} prompt{'s' * (np_ > 1)}{est}</span>"

    def _on_run(self, _):
        prompts = self._prompts()
        if self.c is None or not prompts:
            self.w_prog.value = "<span class='cdemo-note'>Build a concept and type a prompt first.</span>"; return
        k = self._kwargs()
        if not k["modes"]:
            self.w_prog.value = "<span class='cdemo-note'>Tick at least one mode.</span>"; return
        n = len(self.cs.conditions(self.c, k["layers"], None, k["modes"], k["ablate_strengths"], k["bands"], None, k["ablate_positions"],
                                   k["amplify_positions"], k["amplify_strengths"], k["suppress_strengths"]))
        self.b_build.disabled = self.b_run.disabled = True
        self.bar.max, self.bar.value, self.bar.layout.visibility = n, 0, "visible"
        self.w_prog.value = f"0/{n} · generating…"
        gen_kw = dict(do_sample=True, temperature=0.7) if self.w_sample.value else {}
        old, t0 = self.cs.max_new_tokens, time.time()
        try:
            self.cs.max_new_tokens = self.w_maxtok.value
            with self.log:
                print(f"--- run «{self.c.name}» on {len(prompts)} prompt(s), {n} conditions")
            with contextlib.redirect_stdout(_Progress(self.bar, self.w_prog, self.log)):
                self.res = self.cs.run(self.c, prompts, judge=self.w_judge.value, collateral=self.w_coll.value, **k, **gen_kw)
            self.sec_per_cond = (time.time() - t0) / n / max(len(prompts), 1) ** 0.3
            self.w_prog.value = f"<span class='cdemo-note'>done: {n} conditions in {time.time() - t0:.0f}s</span>"
            self._render()
        except Exception:
            self.log.append_stdout(traceback.format_exc())
            self.w_prog.value = "<span class='cdemo-note' style='color:#ec4647'>failed: open the log below</span>"
            self.acc_log.selected_index = 0
        finally:
            self.cs.max_new_tokens = old
            self.b_build.disabled = self.b_run.disabled = False
            self.bar.layout.visibility = "hidden"
            self._count()

    def _crit(self):
        return dict(max_repetition=self.w_maxrep.value, min_length=self.w_minlen.value, min_fluency=self.w_minflu.value,
                    max_collateral=self.w_maxcoll.value, tolerance=self.w_tol.value)

    def _render(self):
        if self.res is None: return
        res, c = self.res, self.c
        self.out_res.clear_output()
        with self.out_res:
            if not c.keywords and not ("presence" in res and res.presence.notna().any()):
                display(HTML("<div class='cdemo-note'>No keywords and no judge: the effect is unmeasured, so the condition shown per mode is "
                             "just the least repetitive. Add keywords and rebuild, or tick the judge.</div>"))
            if self.w_view.value == "best":
                self.cs.show(res, c, best=True, **self._crit())
                t = self.cs.best(res, **self._crit())
                cols = [x for x in ["mode", "condition", "effect", "coherent", "chosen", "repetition", "length", "keyword_hits", "presence", "fluency", "collateral", "note"] if x in t]
                acc = W.Accordion([W.Output()], titles=(f"Full ranking ({len(t)} conditions; effect = change in {t.attrs['effect_measure']} vs baseline)",), selected_index=None)
                with acc.children[0]:
                    display(t[cols].sort_values(["mode", "effect"], ascending=[True, False]).style.hide(axis="index").format(precision=2)
                            .apply(lambda r: ["font-weight:600" if r.chosen else ("opacity:.5" if not r.coherent else "")] * len(r), axis=1))
                display(acc)
            else:
                self.cs.show(res, c)
                display(self.cs.summary(res).round(2))
