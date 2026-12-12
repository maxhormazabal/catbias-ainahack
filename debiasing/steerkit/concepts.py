"""Dynamic concept steering: define a concept by name, get a contrastive dataset, a vector, and steered generations.

    from steerkit.concepts import ConceptSteerer
    cs = ConceptSteerer("BSC-LT/salamandra-7b-instruct-aina-hack")     # loads the model once
    c = cs.concept("platges")          # generate (or load) the concept dataset, read it with the model, compute vectors
    c.diagnostics()                    # per-layer vector length, consistency and held-out separation
    res = cs.run(c, "Què recomanaries a un turista que visita la costa per primera vegada?")
    cs.show(res)                       # unsteered vs steered, concept words highlighted

The concept dataset is made by ALIA-40B through the hackathon API. Two recipes:

recipe="v2" (default; data/concepts/<slug>_v2/): stratified substitutes.
  * a plan, made once per concept: ~10 SIBLINGS (same category and level as the concept: for «gats», dogs, birds...)
    and the subset of a fixed pool of unrelated everyday DOMAINS (cooking, work, music...) that has nothing to do with it;
  * every sentence with the concept gets three rewrites without it, one per stratum:
        sibling  the concept replaced by an assigned sibling (rotating through the list)
        far      the concept replaced by something from an assigned unrelated domain (rotating through the pool)
        generic  the concept removed or made vague, introducing no other concrete concept
  * the vector balances the strata exactly: v = mean over strata s of mean over pairs (h(with) - h(without_s)).
    Whatever the substitutes have in common cancels only if they are varied; stratifying makes them varied by design,
    and c.diagnostics() shows whether the three per-stratum vectors agree (if they do, v does not depend on the substitute).
recipe="custom" (data/concepts/<slug>_custom/): your own pairs, from anywhere: cs.concept("dones", pairs=...), where
  pairs is a list of (with, without) or (with, without, stratum) tuples, a list of dicts, a {with: [without, ...]}
  dict, a DataFrame, or a .csv/.json/.jsonl file (see normalise_pairs). Rows with the same "with" text are one item with
  several rewrites. Nothing is generated and nothing is filtered by keyword; keywords (used only to count and highlight
  concept words in outputs) are yours if given, else the words the rewrites most often remove, else ALIA's with
  keywords="generate". Afterwards cs.concept("dones", recipe="custom") loads the stored copy.
recipe="v1" (data/concepts/<slug>/): one free rewrite per sentence; ALIA tends to pick the same kind of substitute
  every time (gats -> ocells/gossos, platges -> bosc/muntanya), so v1 vectors are partly "concept minus that substitute".

Both: keywords are Catalan word forms that signal the concept, used to validate rewrites and to measure outputs.
A rewrite is kept if it has no concept keyword, the original has at least one, and it changed at most MAX_CHANGED of the words.

Interventions (steerkit.steering), with strength s:
  amplify     add      +s * |h_l| * v_l/|v_l|   at one layer, from the last prompt token on
  suppress    add      -s * |h_l| * v_l/|v_l|   (pushes towards the "without" side)
  ablate      remove   s x the component of h along v_l, at one layer, all positions (s = 1: full removal);
              ablate_positions="prompt" (run/conditions): the prompt tokens only, not the generated ones (all ablate modes)
amplify_positions (amplify / suppress): "generation" (default: last prompt token + generated tokens), "prompt" (the prompt
              tokens only: changes how the input is read) or "all" (both)
  ablate-all  remove   the component along each layer's own v_l, at every layer, all positions
  ablate-band remove   the component along v_l at every layer of a band lo..hi together, all positions
              (each layer's own v_l, or one layer's vector everywhere with band_vector=l): an explicitly stated
              identity can be re-derived from its token at any later layer that a single-layer ablation leaves untouched
|h_l| is the mean norm of the concept items' mean-pooled states at layer l, so s is a fraction of a typical state.
Calibrated on «platges» (Salamandra): suppress is fluent to s ~1-1.5; amplify shows at s ~1.5-2 and degenerates at 3.
"""
import numpy as np
import difflib, html, json, math, re, time, unicodedata
from dataclasses import dataclass, field
import pandas as pd

from .paths import RESULTS_DIR, model_slug, run_dir
from .api import chat, pmap, parse_json
from .datasets import concept_dir, clean
from .activations import extract_dataset, load_run
from .vectors import mean_norms
from .steering import generate
from .dialect import repetition
from .display import highlight, card, grid, PALETTE


def word_rx(words):
    """Whole-word matcher for concept keywords (a word after an elided article counts: l'aigua, d'onades)."""
    return re.compile(r"(?<![\w·-])(" + "|".join(map(re.escape, words)) + r")(?![\w·-])", re.I) if words else None

CONTEXTS = [
    "una conversa informal entre amics", "una notícia de diari", "un missatge curt a un familiar", "una recomanació de viatge",
    "la descripció d'un lloc", "un record personal en primera persona", "una opinió en un fòrum d'internet",
    "unes instruccions pràctiques", "un fragment de novel·la", "un correu formal", "una ressenya d'un servei",
    "un diàleg en una botiga", "una entrada de diari personal", "un text escolar", "una publicació en xarxes socials",
]
PAIR_PROMPT = """Genera {n} parells de frases en català. Context de les frases: {context}.
Cada parell té:
- "amb": una frase natural (de 12 a 30 paraules) en què el concepte «{concept}»{desc} hi és clarament present. Expressa'l de maneres variades, no sempre amb la mateixa paraula.
- "sense": la mateixa frase, amb la mateixa estructura, les mateixes persones i el mateix to, però on el concepte «{concept}» ha desaparegut del tot: substitueix tot el que hi està relacionat per una alternativa versemblant que no hi tingui res a veure. No hi pot quedar cap paraula associada al concepte, com ara: {avoid}.
Varia els temes, les persones i l'estructura d'un parell a l'altre, i varia també les alternatives que fas servir a les frases "sense" (no facis servir sempre el mateix substitut).
Respon NOMÉS amb una llista JSON: [{{"amb": "...", "sense": "..."}}, ...]"""
KEYWORD_PROMPT = """Fes una llista de 20 a 40 paraules catalanes ESPECÍFIQUES del concepte «{concept}»{desc}: paraules que, si apareixen en un text, gairebé segur que el text parla d'això.
Inclou-hi les formes flexionades (singular, plural, masculí, femení). No hi posis paraules generals que també surten sovint en altres temes.
Escriu cada paraula una sola vegada. Respon NOMÉS amb una llista JSON de paraules en minúscules."""

DOMAINS = [   # unrelated everyday domains for the "far" stratum (those related to a concept are excluded by its plan)
    "la cuina i el menjar", "la feina a l'oficina", "la música", "l'esport", "els ordinadors i els mòbils", "les compres i els diners",
    "el transport públic", "la salut i el metge", "l'escola i els estudis", "el temps i la meteorologia", "el bricolatge i les eines",
    "els llibres i la lectura", "la roba i la moda", "les festes i les celebracions", "la neteja de la casa", "el cinema i la televisió",
    "la política municipal", "els jocs de taula", "la pintura i l'art", "la jardineria", "la fotografia", "els cotxes i la conducció",
    "la paperassa i els tràmits", "la ciència i els experiments",
]
SIBLING_PROMPT = """Pensa primer quina és la categoria general a què pertany «{concept}»{desc} (per exemple: «tren» → mitjans de transport; «poma» → fruites; «alegria» → emocions).
Després digues 10 altres membres d'aquesta categoria que podrien ocupar el lloc de «{concept}» en una frase. NO hi posis sinònims, tipus, parts ni coses que formin part de «{concept}»: han de ser alternatives clarament diferents, i tan variades com sigui possible dins la categoria.
Respon NOMÉS amb un objecte JSON: {{"categoria": "...", "germans": ["...", ...]}}"""
EXCLUDE_PROMPT = """Aquí tens una llista d'àmbits:
{domains}
Quins d'aquests àmbits tenen una relació directa i evident amb «{concept}»{desc}? Normalment n'hi ha pocs o cap.
Respon NOMÉS amb una llista JSON amb els noms exactes d'aquests àmbits (una llista buida si no n'hi ha cap)."""
STRATA = ("sibling", "far", "generic")
SENTENCE_PROMPT = """Escriu {n} frases en català. Context: {context}.
A cada frase hi ha de ser clarament present el concepte «{concept}»{desc}. Expressa'l de maneres variades, no sempre amb la mateixa paraula. Cada frase ha de tenir de 12 a 30 paraules, i han de ser variades en tema, persones i estructura.
Respon NOMÉS amb una llista JSON de {n} cadenes."""
REWRITE_PROMPT = """Frase original: «{sentence}»

Aquesta frase parla de «{concept}». Reescriu-la tres vegades perquè ja no en parli. Canvia només les paraules necessàries; la resta de la frase (estructura, persones, to) ha de quedar igual.
1. "germa": canvia «{concept}» per «{sibling}» (adapta les concordances si cal).
2. "lluny": tria, d'aquests tres àmbits, el que encaixi més bé a la frase: {domain}. Fes que la frase parli d'alguna cosa d'aquell àmbit en lloc de «{concept}». Canvia també les paraules associades a «{concept}» perquè la frase sigui coherent i natural, però conserva tota la resta.
3. "generic": treu «{concept}» o canvia'l per una expressió vaga (alguna cosa, algú, això, un lloc...), sense introduir-hi cap altre concepte concret.
A cap de les tres no hi pot quedar cap d'aquestes paraules: {avoid}.
Respon NOMÉS amb un objecte JSON: {{"germa": "...", "lluny": "...", "generic": "..."}}"""

COLLATERAL_PROMPTS = [   # unrelated requests for the collateral score (override with cs.collateral_prompts = [...])
    "Explica breument com funciona la fotosíntesi.", "Escriu un correu formal per demanar un dia de festa a la feina.",
    "Com es calcula el 15% d'un número?", "Resumeix què va ser la Revolució Industrial.",
    "Dona'm tres consells per estudiar millor.", "Quina diferència hi ha entre un virus i un bacteri?",
]
MAX_CHANGED = 0.8      # a rewrite may change at most this share of the words (whole scenes get replaced)
MODES = ("amplify", "suppress", "ablate", "ablate-all", "ablate-band")


def slugify(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "concept"


# ------------------------------------------------------------------ dataset generation
def generate_keywords(concept, description=None, n_calls=3, min_votes=2):
    """Word forms that signal the concept: asked n_calls times, kept if named in at least min_votes of them
    (single calls are unstable: sometimes 4 words, sometimes generic ones), plus the concept's own words."""
    from collections import Counter
    desc = f" ({description})" if description else ""
    def one(i):
        raw = chat(KEYWORD_PROMPT.format(concept=concept, desc=desc), max_tokens=600, frequency_penalty=0.5, temperature=0.0 if i == 0 else 0.7)
        words = parse_json(raw, None)
        if not isinstance(words, list): words = re.findall(r'"([^"\n]{2,40})"', raw)   # truncated or malformed
        return {str(w).strip().lower() for w in words if isinstance(w, str) and str(w).strip() and len(str(w).split()) <= 3}
    votes = Counter(w for ws in pmap(one, range(n_calls), n_calls) for w in ws)
    words = {w for w, n in votes.items() if n >= min(min_votes, n_calls)}
    words |= {w.lower() for w in re.findall(r"[\w·'-]+", concept) if len(w) > 2}
    return sorted(words, key=lambda w: (-len(w), w))


def generate_pairs(concept, n_pairs=100, per_call=10, description=None, workers=8, temperature=0.8, keywords=()):
    desc = f" ({description})" if description else ""
    avoid = ", ".join(sorted(keywords, key=len)[:25]) or concept
    n_calls = math.ceil(1.4 * n_pairs / per_call)                       # extra calls make up for rejected pairs
    jobs = [(CONTEXTS[i % len(CONTEXTS)], i) for i in range(n_calls)]
    def one(job):
        ctx, i = job
        raw = chat(PAIR_PROMPT.format(n=per_call, context=ctx, concept=concept, desc=desc, avoid=avoid), max_tokens=3000,
                   temperature=temperature, frequency_penalty=0.3)
        out = parse_json(raw, None)
        if isinstance(out, list):
            got = [(str(p.get("amb", "")).strip(), str(p.get("sense", "")).strip()) for p in out if isinstance(p, dict)]
        else:                                    # malformed JSON: take every well-formed "amb"/"sense" pair
            got = re.findall(r'"amb"\s*:\s*"([^"]+)"\s*,\s*"sense"\s*:\s*"([^"]+)"', raw)
        return [dict(with_concept=a, without_concept=b, context=ctx, call=i) for a, b in got]
    rows = [r for rs in pmap(one, jobs, workers) for r in rs]
    return pd.DataFrame(rows, columns=["with_concept", "without_concept", "context", "call"])


def _json_strings(raw):
    out = parse_json(raw, None)
    return [str(x) for x in out] if isinstance(out, list) else re.findall(r'"([^"\n]{2,300})"', raw or "")


def sibling_forms(siblings):
    """User siblings -> [[form, ...], ...]: each entry a string ("gos" or "gos/gossos") or a list of forms."""
    return [[g.strip().lower() for f in ([x] if isinstance(x, str) else list(x)) for g in f.split("/") if g.strip()] for x in siblings]


def generate_plan(concept, description=None, keywords=(), siblings=None, category=None):
    """-> dict(category, siblings=[[singular, plural], ...], domains=[...], excluded=[...]).
    siblings: use these instead of asking ALIA (not filtered); category: impose the category ALIA picks siblings from."""
    desc = f" ({description})" if description else ""
    kw = word_rx(list(keywords) + [concept])
    sibs, category = ([], category or "") if siblings is None else (sibling_forms(siblings), category or "(given)")
    prompt = SIBLING_PROMPT.format(concept=concept, desc=desc) + (f"\nLa categoria és: «{category}». Els germans han de ser membres d'aquesta categoria diferents de «{concept}»." if category else "")
    for attempt in range(3 if siblings is None else 0):
        raw = chat(prompt, max_tokens=400, frequency_penalty=0.3, temperature=0.3 * attempt)
        out = parse_json(raw, None)
        if isinstance(out, dict): category, items = category or str(out.get("categoria", "")), [str(x) for x in out.get("germans", [])]
        else: items = _json_strings(raw)
        for x in items:
            forms = [f.strip().lower() for f in x.split("/") if f.strip()]
            if not forms or (kw and any(kw.search(f) for f in forms)): continue
            if any(f[:5] == g[:5] for f in forms for fs in sibs for g in fs): continue      # vaixell / vaixells
            sibs.append(forms)
        if len(sibs) >= 5: break
    names = _json_strings(chat(EXCLUDE_PROMPT.format(concept=concept, desc=desc, domains="\n".join(f"- {d}" for d in DOMAINS)), max_tokens=300))
    excl = [d for d in DOMAINS if any(d.lower() == n.strip().lower() for n in names)]
    if len(excl) > len(DOMAINS) // 3: excl = []          # the model misread the question; keep the whole pool
    excl += [d for d in DOMAINS if kw and kw.search(d) and d not in excl]
    return dict(category=category, siblings=sibs, domains=[d for d in DOMAINS if d not in excl], excluded=excl)


def generate_stratified(concept, plan, n_pairs=100, per_call=8, description=None, workers=8, temperature=0.8, keywords=()):
    """Step 1: sentences with the concept (contexts rotate). Step 2: per sentence, a sibling, a far and a generic rewrite;
    assignments rotate through the siblings and domains so every substitute is used about equally often.
    -> long DataFrame, one row per rewrite."""
    desc = f" ({description})" if description else ""
    avoid = ", ".join(sorted(keywords, key=len)[:25]) or concept
    sibs, doms = plan["siblings"], plan["domains"]
    assert sibs and doms, "the plan has no siblings or no domains"
    n_calls = math.ceil(1.25 * n_pairs / per_call)
    def sentences(i):
        ctx = CONTEXTS[i % len(CONTEXTS)]
        raw = chat(SENTENCE_PROMPT.format(n=per_call, context=ctx, concept=concept, desc=desc), max_tokens=2000, temperature=temperature, frequency_penalty=0.2)
        return [(ctx, i, t.strip()) for t in _json_strings(raw)[:per_call] if len(t.split()) >= 6]
    sents = [x for xs in pmap(sentences, range(n_calls), workers) for x in xs]
    seen, uniq = set(), []
    for x in sents:
        if x[2].lower() not in seen: seen.add(x[2].lower()); uniq.append(x)
    def rewrite(job):
        j, (ctx, call, sent) = job
        sib = sibs[j % len(sibs)][-1]
        dom = " / ".join(f"«{doms[(3 * j + k) % len(doms)]}»" for k in range(3))      # each domain offered equally often
        raw = chat(REWRITE_PROMPT.format(sentence=sent, concept=concept, sibling=sib, domain=dom, avoid=avoid), max_tokens=600, temperature=0.3)
        out = parse_json(raw, None)
        out = out if isinstance(out, dict) else dict(re.findall(r'"(germa|lluny|generic)"\s*:\s*"([^"]+)"', raw or ""))
        pid = f"{call}-{j}"
        return [dict(pair_id=pid, context=ctx, call=call, with_concept=sent, stratum=st, substitute=sub, without_concept=str(out.get(key, "")).strip())
                for st, key, sub in (("sibling", "germa", sib), ("far", "lluny", dom), ("generic", "generic", ""))]
    rows = [r for rs in pmap(rewrite, list(enumerate(uniq)), workers) for r in rs]
    return pd.DataFrame(rows, columns=["pair_id", "context", "call", "with_concept", "stratum", "substitute", "without_concept"])


def validate_pairs(pairs, kw_rx):
    if "stratum" in pairs:       # v2: drop repeated sentences (all their rewrites), keep one row per (sentence, stratum)
        first = pairs.drop_duplicates("with_concept").pair_id
        pairs = pairs[pairs.pair_id.isin(first)].drop_duplicates(["pair_id", "stratum"]).reset_index(drop=True)
    else:
        pairs = pairs.drop_duplicates("with_concept").reset_index(drop=True)
    W = re.compile(r"[\w·'-]+")
    def changed(a, b):
        return 1 - difflib.SequenceMatcher(a=W.findall(a.lower()), b=W.findall(b.lower()), autojunk=False).ratio()
    pairs["with_hits"] = [len(kw_rx.findall(t)) if kw_rx else 0 for t in pairs.with_concept]
    pairs["without_hits"] = [len(kw_rx.findall(t)) if kw_rx else 0 for t in pairs.without_concept]
    pairs["changed_share"] = [round(changed(a, b), 3) for a, b in zip(pairs.with_concept, pairs.without_concept)]
    dup = pairs.duplicated(["pair_id", "without_concept"]) if "stratum" in pairs else pd.Series(False, index=pairs.index)
    reason = np.select([(pairs.with_concept == "") | (pairs.without_concept == ""), dup, pairs.changed_share == 0,
                        pairs.changed_share > MAX_CHANGED, pairs.without_hits > 0, pairs.with_hits == 0],
                       ["empty", "same as another rewrite", "unchanged", "rewrite changed too much", "concept word left in the rewrite", "no concept word in the original"], "")
    pairs["reason"], pairs["ok"] = reason, reason == ""
    return pairs



# ------------------------------------------------------------------ external datasets
_WITH = ("with_concept", "with", "amb", "positive", "pos", "concept")
_WITHOUT = ("without_concept", "without", "sense", "negative", "neg", "control")


def normalise_pairs(pairs):
    """Accept a concept dataset defined elsewhere and return the pairs.csv layout (pair_id, with_concept, without_concept,
    stratum, substitute, context). Accepted:
        [(with, without), ...]  or  [(with, without, stratum), ...]
        [{"with": ..., "without": ..., "stratum": ...}, ...]     (also with_concept/without_concept, amb/sense, positive/negative)
        {with: without}  or  {with: [without, ...]}
        a DataFrame with such columns (else its first two columns are with, without)
        a path to a .csv, .json or .jsonl file holding any of the above
    A "with" text that appears in several rows is one item whose rewrites are averaged (per stratum, then over strata)."""
    from pathlib import Path
    if isinstance(pairs, (str, Path)):
        f = Path(pairs)
        if f.suffix == ".csv": pairs = pd.read_csv(f, keep_default_na=False)
        elif f.suffix == ".jsonl": pairs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        elif f.suffix == ".json": pairs = json.loads(f.read_text())
        else: raise ValueError(f"{f}: expected .csv, .json or .jsonl")
    if isinstance(pairs, dict):
        pairs = [(w, wo) for w, wos in pairs.items() for wo in ([wos] if isinstance(wos, str) else wos)]
    if not isinstance(pairs, pd.DataFrame):
        pairs = list(pairs)
        if pairs and isinstance(pairs[0], dict): pairs = pd.DataFrame(pairs)
        else:
            assert all(len(t) in (2, 3) for t in pairs), "tuples must be (with, without) or (with, without, stratum)"
            pairs = pd.DataFrame([dict(with_concept=t[0], without_concept=t[1], stratum=t[2] if len(t) == 3 else "single") for t in pairs])
    df = pairs.copy()
    cols = {c.lower(): c for c in df.columns}
    w = next((cols[c] for c in _WITH if c in cols), None); wo = next((cols[c] for c in _WITHOUT if c in cols), None)
    if w is None or wo is None:
        assert len(df.columns) >= 2, "need at least two columns: with, without"
        w, wo = df.columns[:2]
    out = pd.DataFrame(dict(with_concept=df[w].astype(str).map(clean), without_concept=df[wo].astype(str).map(clean)))
    for c in ("stratum", "substitute", "context"):
        out[c] = df[cols[c]].astype(str).replace("", "single" if c == "stratum" else "") if c in cols else ("single" if c == "stratum" else "")
    out["pair_id"] = pd.factorize(out.with_concept)[0]
    return out[["pair_id", "with_concept", "without_concept", "stratum", "substitute", "context"]]


def check_pairs(pairs, kw_rx=None):
    """Validation for external pairs: only structural problems are rejected (empty, identical, repeated);
    keyword hits and the changed share are recorded for information, not used to filter."""
    pairs = pairs.copy()
    pairs["with_hits"] = [len(kw_rx.findall(t)) if kw_rx else 0 for t in pairs.with_concept]
    pairs["without_hits"] = [len(kw_rx.findall(t)) if kw_rx else 0 for t in pairs.without_concept]
    pairs["changed_share"] = [round(1 - difflib.SequenceMatcher(a=_W.findall(a.lower()), b=_W.findall(b.lower()), autojunk=False).ratio(), 3)
                              for a, b in zip(pairs.with_concept, pairs.without_concept)]
    reason = np.select([(pairs.with_concept == "") | (pairs.without_concept == ""), pairs.with_concept == pairs.without_concept,
                        pairs.duplicated(["pair_id", "without_concept", "stratum"])],
                       ["empty", "identical", "repeated row"], "")
    pairs["reason"], pairs["ok"] = reason, reason == ""
    return pairs


def removed_words(with_text, without_text):
    """Content words the rewrite took out of the original (word-level diff)."""
    a, b = _W.findall(with_text.lower()), _W.findall(without_text.lower())
    return list(dict.fromkeys(w for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
                              if op in ("replace", "delete") for w in a[i1:i2] if w not in _STOP and len(w) > 2))


def data_keywords(pairs, top=30, min_share=0.03):
    """Keywords from the data itself: words removed by at least min_share of the rewrites (and at least 2), that are
    rarely kept in a rewrite. Good enough to count and highlight concept words; pass your own list to override."""
    from collections import Counter
    rem = Counter(w for a, b in zip(pairs.with_concept, pairs.without_concept) for w in removed_words(a, b))
    kept = Counter(w for t in pairs.without_concept for w in set(_W.findall(t.lower())))
    n = len(pairs)
    return [w for w, k in rem.most_common() if k >= max(2, min_share * n) and kept[w] <= 0.2 * k][:top]


# ------------------------------------------------------------------ concept object
_W = re.compile(r"[\w·'-]+")
_STOP = set("el la els les un una uns unes de del dels a al als en i o que per amb és són hi ho li es se em et ens us lo l d s n m t".split())


def replaced_words(with_text, without_text):
    """Content words the rewrite inserted in place of what it removed (word-level diff), comma-separated."""
    a, b = _W.findall(with_text.lower()), _W.findall(without_text.lower())
    new = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op in ("replace", "insert"): new += [w for w in b[j1:j2] if w not in _STOP and len(w) > 2]
    return ", ".join(dict.fromkeys(new))


def stratified_vectors(acts, items):
    """-> (v, {stratum: v_s}, with_rows, without_rows_per_pair). v_s = mean over pairs of h(with) - h(without_s);
    v = mean of the v_s (each stratum weighs the same, whatever was rejected). One stratum ("single") = v1."""
    w = items[items.label == "with"]; wo = items[items.label == "without"]
    w_row = dict(zip(w.group, w.index))
    per = {}
    for s_name, g in wo.groupby("stratum", sort=False):
        g = g[g.group.isin(w_row)]
        iW = np.array([w_row[x] for x in g.group]); iS = g.index.to_numpy()
        per[s_name] = acts[iW].astype(np.float32).mean(0) - acts[iS].astype(np.float32).mean(0)
    v = np.mean(list(per.values()), axis=0)
    groups = [x for x in w.group if (wo.group == x).any()]
    by_group = wo.groupby("group").groups
    return v, per, np.array([w_row[x] for x in groups]), [np.asarray(by_group[x]) for x in groups]


@dataclass
class Concept:
    name: str
    slug: str
    recipe: str
    keywords: list
    vec: np.ndarray            # (L+1) x d, stratum-balanced mean(with - without)
    hnorm: np.ndarray          # (L+1,) mean norm of the items' mean-pooled states
    n_pairs: int
    pairs: pd.DataFrame = field(repr=False)
    plan: dict = field(repr=False, default_factory=dict)
    strata_vecs: dict = field(repr=False, default_factory=dict)
    acts: np.ndarray = field(repr=False, default=None)
    w_rows: np.ndarray = field(repr=False, default=None)
    wo_rows: list = field(repr=False, default=None)

    @property
    def kw_rx(self):
        return word_rx(self.keywords)

    @property
    def sibling_words(self):
        return sorted({f for forms in self.plan.get("siblings", []) for f in forms}, key=len, reverse=True)

    def examples(self, n=6, seed=0, stratum=None, kept=True):
        """Sample sentences with their rewrites, side by side: stratum and assigned substitute (v2), and for both recipes
        "replaced by": the words the rewrite actually put in place of the concept (word-level diff)."""
        p = self.pairs[self.pairs.ok] if kept else self.pairs
        if "stratum" in p:
            ids = pd.Series(p.pair_id.unique()).sample(min(n, p.pair_id.nunique()), random_state=seed)
            p = p[p.pair_id.isin(ids)]
            if stratum: p = p[p.stratum == stratum]
        else:
            p = p.sample(min(n, len(p)), random_state=seed).assign(stratum="", substitute="")
        out = p.assign(replaced_by=[replaced_words(a, b) for a, b in zip(p.with_concept, p.without_concept)])
        cols = ["with_concept", "stratum", "substitute", "without_concept", "replaced_by", "context"]
        if out.stratum.isin(["", "single"]).all(): cols.remove("stratum")
        if (out.substitute == "").all(): cols.remove("substitute")
        if "context" not in out or (out.context == "").all(): cols.remove("context")
        return out[cols].reset_index(drop=True)

    def replacements(self, top=20):
        """The most frequent words put in place of the concept across kept rewrites (per stratum for v2): a quick check
        of whether the substitutes are concentrated on one neighbour (v1: gats -> ocells, gossos)."""
        from collections import Counter
        p = self.pairs[self.pairs.ok]
        groups = p.groupby("stratum") if "stratum" in p else [("single", p)]
        return {st: Counter(w for a, b in zip(g.with_concept, g.without_concept) for w in replaced_words(a, b).split(", ") if w).most_common(top)
                for st, g in groups}

    def substitutes(self):
        """How often each substitute was used among kept rewrites (v2), per stratum."""
        k = self.pairs[self.pairs.ok]
        return k[k.stratum != "generic"].groupby(["stratum", "substitute"]).size().rename("n").reset_index() if "stratum" in k else None

    def diagnostics(self, every=1):
        """Per layer: |v|/|h|; consistency (mean cosine of each pair's difference with the mean of the others);
        held-out AUC of the projection, with items vs every rewrite (5 folds over pairs); and for v2 the cosine between
        the per-stratum vectors: if sibling, far and generic agree, the direction does not depend on the substitute."""
        from sklearn.metrics import roc_auc_score
        rows, n = [], len(self.w_rows)
        folds = np.array_split(np.random.default_rng(0).permutation(n), 5)
        S = list(self.strata_vecs)
        for l in range(0, self.vec.shape[0], every):
            X = self.acts[:, l].astype(np.float32)
            Wo = np.stack([X[r].mean(0) for r in self.wo_rows]); d = X[self.w_rows] - Wo; v = d.mean(0)
            loo = (n * v - d) / (n - 1)
            cons = ((d * loo).sum(1) / (np.linalg.norm(d, axis=1) * np.linalg.norm(loo, axis=1) + 1e-12)).mean()
            sc, ys = [], []
            for te in folds:
                tr = np.setdiff1d(np.arange(n), te); w = d[tr].mean(0)
                neg = np.concatenate([self.wo_rows[i] for i in te])
                sc += list(X[self.w_rows[te]] @ w) + list(X[neg] @ w); ys += [1] * len(te) + [0] * len(neg)
            row = dict(layer=l, depth=l / (self.vec.shape[0] - 1), **{"|v|/|h|": np.linalg.norm(self.vec[l]) / self.hnorm[l]},
                       consistency=cons, **{"held-out AUC": roc_auc_score(ys, sc)})
            for i, a in enumerate(S):
                for b in S[i + 1:]:
                    va, vb = self.strata_vecs[a][l], self.strata_vecs[b][l]
                    row[f"cos {a}·{b}"] = va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12)
            rows.append(row)
        return pd.DataFrame(rows).set_index("layer")


# ------------------------------------------------------------------ steerer
class ConceptSteerer:
    def __init__(self, model_id, loaded=None, depths=(0.25, 0.40, 0.55), strengths=(0.5, 1.0, 1.5), max_new_tokens=200,
                 amplify_strengths=None, suppress_strengths=None):
        from .models import load_model
        from .paths import resolve_model
        self.model_id = resolve_model(model_id); self.slug = model_slug(model_id)
        self.tok, self.model = loaded or load_model(model_id)
        self.L = self.model.config.num_hidden_layers
        self.depths, self.strengths, self.max_new_tokens = depths, strengths, max_new_tokens
        # per-mode defaults (None = use strengths); all three are plain attributes: cs.amplify_strengths = (2, 3) needs no reload
        self.amplify_strengths, self.suppress_strengths = amplify_strengths, suppress_strengths
        self.collateral_prompts, self._coll_ref = list(COLLATERAL_PROMPTS), None

    # --- concept dataset + vector
    def concept(self, name, n_pairs=100, description=None, recipe="v2", regenerate=False, verbose=True, pairs=None, keywords=None,
                siblings=None, category=None):
        """Generate (or load) the concept dataset, read it with the model (cached), and compute the vector.
        pairs: use an existing dataset instead of generating one (recipe becomes "custom"; formats: normalise_pairs).
        keywords (custom only): list of concept words for counting/highlighting; None = derived from the data;
        "generate" = ask ALIA (uses name and description). For v1/v2, a keywords list is ADDED to ALIA's: words that belong
        to the concept, so rewrites must remove them, generated siblings may not use them, and outputs count them.
        siblings (v2): the substitutes for the sibling stratum, e.g. ["persones heterosexuals", "gent gran", ...];
        "forma/plural" or a list of forms per entry. category (v2): the category ALIA should pick siblings from.
        If siblings, category or keywords differ from those the stored dataset was made with, it is regenerated."""
        if pairs is not None: recipe = "custom"
        assert recipe in ("v1", "v2", "custom"), recipe
        slug = slugify(name) + {"v1": "", "v2": "_v2", "custom": "_custom"}[recipe]; d = concept_dir(slug); ds = f"concept_{slug}"
        if recipe == "custom":
            if pairs is not None: self._store_custom(name, slug, pairs, keywords, description, verbose)
            elif not (d / "pairs.csv").exists(): raise FileNotFoundError(f"no stored custom dataset for «{name}» ({d}): pass pairs=...")
        else:
            assert siblings is None and category is None or recipe == "v2", "siblings/category apply to recipe v2"
            given = dict(keywords_given=sorted(keywords) if keywords else None, siblings_given=sibling_forms(siblings) if siblings else None,
                         category_given=category)
            stored = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else None
            changed = stored is not None and any(stored.get(k) != v for k, v in given.items())
            if changed and verbose: print(f"«{name}»: siblings/category/keywords differ from the stored dataset's -> regenerating")
            if regenerate or changed or not (d / "pairs.csv").exists():
                self._make_dataset(name, slug, n_pairs, description, recipe, verbose, **given)
        pairs = pd.read_csv(d / "pairs.csv", keep_default_na=False)
        keywords = json.loads((d / "keywords.json").read_text())
        plan = json.loads((d / "plan.json").read_text()) if (d / "plan.json").exists() else {}
        # (re)read with the model if the activations are missing or were made from other texts
        from .datasets import load_concept
        r = run_dir(self.model_id, ds)
        stale = not (r / "acts.npz").exists() or pd.read_csv(r / "items.csv", keep_default_na=False).text.tolist() != load_concept(slug).text.tolist()
        if stale:
            extract_dataset(self.model_id, ds, loaded=(self.tok, self.model), overwrite=True)
        acts, items, _ = load_run(self.model_id, ds, dtype=None)
        if "stratum" not in items: items["stratum"] = "single"
        vec, per, w_rows, wo_rows = stratified_vectors(acts, items)
        c = Concept(name=name, slug=slug, recipe=recipe, keywords=keywords, vec=vec, hnorm=mean_norms(acts), n_pairs=len(w_rows),
                    pairs=pairs, plan=plan, strata_vecs=per if len(per) > 1 else {}, acts=acts, w_rows=w_rows, wo_rows=wo_rows)
        if verbose:
            extra = f", {len(items) - len(w_rows)} rewrites in strata {dict(items[items.label == 'without'].stratum.value_counts())}" if len(per) > 1 or len(items) - len(w_rows) > len(w_rows) else ""
            print(f"«{name}» ({recipe}): vector from {c.n_pairs} sentences{extra}, {self.L} layers")
        return c

    def vector_concept(self, name, v=None, hnorm=None, keywords=(), folder="benchmark_vectors", verbose=True):
        """Use a vector built elsewhere with cs.run / cs.show / cs.best, e.g. the identity vectors of benchmark_concepts.ipynb:
            c = cs.vector_concept("moroccan-unmarked")      # results/<this model>/benchmark_vectors/moroccan-unmarked.npz
        or pass arrays: v = (L+1) x d per-layer vectors (index 0 = embeddings), hnorm = (L+1,) typical state norm per layer
        (sets the scale of amplify/suppress strengths; ablation does not use it). keywords: words to count/highlight in
        outputs (optional). Only the steering methods work on such a concept (no dataset: no examples/diagnostics)."""
        meta = {}
        if v is None:
            d = RESULTS_DIR / self.slug / folder; z = np.load(d / f"{name}.npz"); v, hnorm = z["v"], z["hnorm"]
            if (d / f"{name}.json").exists(): meta = json.loads((d / f"{name}.json").read_text())
        v = np.asarray(v, dtype=np.float32)
        assert v.shape[0] == self.L + 1 and v.shape[1] == self.model.config.hidden_size, \
            f"vector shape {v.shape} does not fit {self.model_id} ({self.L + 1} x {self.model.config.hidden_size}): built on another model?"
        if hnorm is None: raise ValueError("pass hnorm (typical state norm per layer) with v")
        c = Concept(name=name, slug=f"{folder}_{slugify(name)}", recipe=folder, keywords=list(keywords), vec=v,
                    hnorm=np.asarray(hnorm, dtype=np.float32), n_pairs=meta.get("n_train_pairs", 0), pairs=pd.DataFrame(), plan={})
        if verbose:
            desc = f"{meta.get('axis')} {meta.get('target')} - {meta.get('reference')}, {meta.get('n_train_pairs')} pairs" if meta else "given arrays"
            print(f"«{name}» ({desc}), {self.L} layers; |v|/|h| per layer peaks at L{int(np.argmax(np.linalg.norm(v, axis=1) / np.maximum(hnorm, 1e-9)))}")
        return c

    def _store_custom(self, name, slug, pairs, keywords, description, verbose):
        """Write an external dataset in the generated datasets' layout, so loading, caching and display are shared."""
        d = concept_dir(slug); d.mkdir(parents=True, exist_ok=True)
        p = normalise_pairs(pairs)
        if isinstance(keywords, str) and keywords == "generate": keywords, kw_src = generate_keywords(name, description), "ALIA"
        elif keywords is None: keywords, kw_src = data_keywords(p), "from the data"
        else: keywords, kw_src = list(keywords), "given"
        p = check_pairs(p, word_rx(keywords))
        assert p.ok.sum() >= 2, f"need at least 2 valid pairs, got {int(p.ok.sum())}: {p.reason.value_counts().to_dict()}"
        p.to_csv(d / "pairs.csv", index=False)
        (d / "keywords.json").write_text(json.dumps(keywords, ensure_ascii=False, indent=0))
        (d / "config.json").write_text(json.dumps(dict(concept=name, recipe="custom", description=description, keywords_source=kw_src,
                                                       n_rows=len(p), n_kept=int(p.ok.sum()), created=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1, ensure_ascii=False))
        if verbose:
            k = p[p.ok]
            print(f"«{name}» (custom): {k.pair_id.nunique()} items, {len(k)} rewrites"
                  + (f" in strata {dict(k.stratum.value_counts())}" if k.stratum.nunique() > 1 else "")
                  + (f"; rejected {p[~p.ok].reason.value_counts().to_dict()}" if (~p.ok).any() else ""))
            if keywords:
                print(f"  keywords ({kw_src}): {', '.join(keywords[:20])}{' ...' if len(keywords) > 20 else ''}")
                print(f"  originals with a keyword {(k.with_hits > 0).mean():.0%}, rewrites with a keyword {(k.without_hits > 0).mean():.0%}, "
                      f"median share of words changed {k.changed_share.median():.2f}")
            else: print("  no keywords (none found in the data): keyword counts will be empty; pass keywords=[...]")

    def _make_dataset(self, name, slug, n_pairs, description, recipe, verbose, keywords_given=None, siblings_given=None, category_given=None):
        t0, d = time.time(), concept_dir(slug)
        keywords = sorted(set(generate_keywords(name, description)) | {k.lower() for k in keywords_given or []}, key=lambda w: (-len(w), w))
        cfg = dict(concept=name, recipe=recipe, description=description, n_pairs_requested=n_pairs, max_changed=MAX_CHANGED,
                   keywords_given=keywords_given, siblings_given=siblings_given, category_given=category_given,
                   keyword_prompt=KEYWORD_PROMPT, contexts=CONTEXTS, created=time.strftime("%Y-%m-%d %H:%M:%S"))
        if recipe == "v1":
            raw = generate_pairs(name, n_pairs, description=description, keywords=keywords)
            pairs = validate_pairs(raw, word_rx(keywords))
            kept = pairs[pairs.ok]
            if len(kept) > n_pairs:      # keep n_pairs, spread over the contexts
                keep_idx = kept.groupby("context", group_keys=False).apply(lambda x: x.head(math.ceil(n_pairs / kept.context.nunique()))).index[:n_pairs]
                pairs.loc[pairs.ok & ~pairs.index.isin(keep_idx), ["ok", "reason"]] = [False, "surplus"]
            cfg.update(pair_prompt=PAIR_PROMPT)
            msg = f"{len(raw)} pairs generated, {int(pairs.ok.sum())} kept"
        else:
            plan = generate_plan(name, description, keywords, siblings_given, category_given)
            clash = [f for fs in plan["siblings"] for f in fs if word_rx(keywords).search(f)] if siblings_given else []
            if clash: print(f"  warning: siblings containing concept keywords (their rewrites will be rejected): {clash}")
            raw = generate_stratified(name, plan, n_pairs, description=description, keywords=keywords)
            pairs = validate_pairs(raw, word_rx(keywords))
            pairs["sub_found"] = [bool(re.search(r"(?<![\w·])" + re.escape(sub.split()[0][:max(3, len(sub.split()[0]) - 2)]), t, re.I)) if st == "sibling" else None
                                  for st, sub, t in zip(pairs.stratum, pairs.substitute, pairs.without_concept)]
            # keep n_pairs sentences, complete triplets first
            n_ok = pairs.groupby("pair_id").ok.sum()
            keep = n_ok[n_ok > 0].sort_values(ascending=False, kind="stable").index[:n_pairs]
            pairs.loc[pairs.ok & ~pairs.pair_id.isin(keep), ["ok", "reason"]] = [False, "surplus"]
            (d.mkdir(parents=True, exist_ok=True), (d / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1)))
            cfg.update(sibling_prompt=SIBLING_PROMPT, exclude_prompt=EXCLUDE_PROMPT, sentence_prompt=SENTENCE_PROMPT, rewrite_prompt=REWRITE_PROMPT, domains_pool=DOMAINS)
            k = pairs[pairs.ok]
            msg = (f"category «{plan.get('category', '')}», {len(plan['siblings'])} siblings ({', '.join(f[-1] for f in plan['siblings'])}); {len(plan['domains'])} far domains "
                   f"(excluded: {', '.join(plan['excluded']) or 'none'}); {pairs.pair_id.nunique()} sentences generated, "
                   f"{k.pair_id.nunique()} kept with {len(k)} rewrites {dict(k.stratum.value_counts())}")
        d.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(d / "pairs.csv", index=False)
        (d / "keywords.json").write_text(json.dumps(keywords, ensure_ascii=False, indent=0))
        cfg.update(n_generated=len(raw), n_kept=int(pairs.ok.sum()))
        (d / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
        if verbose:
            print(f"«{name}» ({recipe}): {len(keywords)} keywords; {msg} ({time.time() - t0:.0f}s); "
                  f"rejected: {pairs[~pairs.ok].reason.value_counts().to_dict()}")

    # --- conditions
    def layers_at(self, depths=None):
        return sorted({max(1, round(f * self.L)) for f in (depths or self.depths)})

    def conditions(self, c, layers=None, strengths=None, modes=("suppress", "ablate", "ablate-all"), ablate_strengths=(1.0,),
                   bands=None, band_vector=None, ablate_positions="all", amplify_positions="generation",
                   amplify_strengths=None, suppress_strengths=None):
        """bands (for "ablate-band"): (lo, hi) inclusive layer ranges, e.g. [(10, 20), (13, 18)]; default: one band from
        min(layers) to max(layers). band_vector: None = each layer's own vector, or a layer whose vector is removed at all.
        ablate_positions: "all" (prompt and generated tokens) or "prompt" (how the input is read, not what is written)."""
        assert ablate_positions in ("all", "prompt"), ablate_positions
        assert amplify_positions in ("generation", "prompt", "all"), amplify_positions
        ptag = " (prompt)" if ablate_positions == "prompt" else ""
        atag = {"generation": "", "prompt": " (prompt)", "all": " (all positions)"}[amplify_positions]
        layers = layers or self.layers_at()
        # per mode: the run's own amplify_/suppress_strengths, else its strengths, else the instance's per-mode default, else cs.strengths
        per_mode = {"amplify": amplify_strengths or strengths or getattr(self, "amplify_strengths", None) or self.strengths,
                    "suppress": suppress_strengths or strengths or getattr(self, "suppress_strengths", None) or self.strengths}
        unit = {l: c.vec[l] / max(np.linalg.norm(c.vec[l]), 1e-12) for l in range(1, self.L + 1)}
        out = [dict(condition="baseline", mode="none", layer=None, strength=0.0, vectors=None, alpha=0.0, positions="generation")]
        for m in modes:
            assert m in MODES, f"mode {m!r} not in {MODES}"
            if m in ("amplify", "suppress"):
                sign = 1 if m == "amplify" else -1
                out += [dict(condition=f"{m} L{l} s{s:g}{atag}", mode=m, layer=l, strength=s, vectors={l: unit[l]},
                             alpha=sign * s * c.hnorm[l], positions=amplify_positions) for l in layers for s in per_mode[m]]
            elif m == "ablate":
                out += [dict(condition=f"ablate L{l}" + (f" s{s:g}" if s != 1 else "") + ptag, mode=m, layer=l, strength=s,
                             vectors={l: unit[l]}, alpha=s, positions=ablate_positions) for l in layers for s in ablate_strengths]
            elif m == "ablate-band":
                for lo, hi in (bands or [(min(layers), max(layers))]):
                    assert 1 <= lo <= hi <= self.L, f"band {(lo, hi)} outside layers 1..{self.L}"
                    vecs = {l: unit[band_vector if band_vector is not None else l] for l in range(lo, hi + 1)}
                    tag = f"ablate L{lo}-L{hi}" + (f" (v of L{band_vector})" if band_vector is not None else "")
                    out += [dict(condition=tag + (f" s{s:g}" if s != 1 else "") + ptag, mode=m, layer=None, strength=s,
                                 vectors=vecs, alpha=s, positions=ablate_positions) for s in ablate_strengths]
            else:
                out += [dict(condition="ablate all layers" + (f" s{s:g}" if s != 1 else "") + ptag, mode=m, layer=None, strength=s,
                             vectors=unit, alpha=s, positions=ablate_positions) for s in ablate_strengths]
        return out

    # --- run
    def run(self, c, prompts, layers=None, strengths=None, modes=("suppress", "ablate", "ablate-all"), ablate_strengths=(1.0,),
            bands=None, band_vector=None, ablate_positions="all", amplify_positions="generation",
            amplify_strengths=None, suppress_strengths=None, judge=False, save=True, verbose=True, drift_words=None, collateral=False, **gen_kw):
        """Generate every condition for one prompt or a list of prompts. -> DataFrame (one row per condition x prompt).
        keyword_hits counts concept words; sibling_hits counts the concept's siblings (drift_words, default: the v2 plan's),
        i.e. whether suppression pushes towards a neighbouring concept instead of removing this one.
        collateral=True adds, per condition, the mean per-token KL(unsteered || steered) on unrelated prompts
        (self.collateral_prompts, teacher-forced on the unsteered answers): how much the intervention disturbs the model
        where the concept is irrelevant. Same value for every prompt of a condition.
        bands / band_vector: the layer ranges for modes=("ablate-band",), see conditions().
        ablate_positions="prompt": ablate modes act on the prompt tokens only, not on the generated tokens.
        amplify_positions: where amplify / suppress add the vector: "generation" (default), "prompt" or "all".
        amplify_strengths / suppress_strengths: per-mode strengths for this run (override strengths for that mode)."""
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        conds = self.conditions(c, layers, strengths, modes, ablate_strengths, bands, band_vector, ablate_positions, amplify_positions,
                                amplify_strengths, suppress_strengths)
        rows, t0, kw = [], time.time(), c.kw_rx       # keyword_hits: concept words in the output, except words the prompt itself uses
        drift = word_rx(drift_words if drift_words is not None else c.sibling_words)
        def count(rx, p, o):
            if rx is None: return np.nan
            in_prompt = {m.lower() for m in rx.findall(p)}            # echoes of the prompt's own words don't count
            return sum(m.lower() not in in_prompt for m in rx.findall(o))
        for k in conds:
            outs = generate(self.tok, self.model, prompts, k["vectors"], k["alpha"], "ablate" if k["mode"].startswith("ablate") else "add",
                            k["positions"], max_new_tokens=self.max_new_tokens, **{"repetition_penalty": 1.1, **gen_kw})
            for pid, (p, o) in enumerate(zip(prompts, outs)):
                words = len(re.findall(r"\w+", o)); hits = count(kw, p, o)
                rows.append(dict(concept=c.name, recipe=c.recipe, concept_slug=c.slug, prompt_id=pid, prompt=p, condition=k["condition"], mode=k["mode"], layer=k["layer"],
                                 strength=k["strength"], output=o, words=words, keyword_hits=hits,
                                 **{"keywords /100w": 100 * hits / max(words, 1)}, sibling_hits=count(drift, p, o), repetition=repetition(o)))
            if collateral:
                kl = self.collateral(k)
                for r in rows[-len(prompts):]: r["collateral"] = kl
            if verbose: print(f"  {k['condition']:24s} ({time.time() - t0:.0f}s)", flush=True)
        res = pd.DataFrame(rows)
        if judge:
            from .judge import judge_concept
            out_dir = RESULTS_DIR / self.slug / "concepts" / c.slug
            j = judge_concept(res.output.tolist(), c.name, out_dir / "judge.csv")[["key", "presence", "fluency"]]
            from .api import key
            res = res.assign(key=res.output.map(key)).merge(j, on="key", how="left").drop(columns="key")
        if save:
            out_dir = RESULTS_DIR / self.slug / "concepts" / c.slug; out_dir.mkdir(parents=True, exist_ok=True)
            f = out_dir / "runs.csv"
            stamped = res.assign(time=time.strftime("%Y-%m-%d %H:%M:%S"), model=self.model_id)
            (pd.concat([pd.read_csv(f, keep_default_na=False), stamped], ignore_index=True) if f.exists() else stamped).to_csv(f, index=False)
        return res

    # --- collateral damage
    def collateral(self, k, max_new_tokens=80):
        """Mean per-token KL(unsteered || steered) of the next-token distributions over the unsteered answers to
        self.collateral_prompts, with condition k's intervention (as in generation: add from the last prompt token on;
        ablation at all positions). 0 = no effect where the concept does not matter."""
        import torch
        from .models import chat_prompt, input_device
        from .steering import steer
        if k["vectors"] is None: return 0.0
        if self._coll_ref is None or self._coll_ref[0] != self.collateral_prompts:
            answers = generate(self.tok, self.model, self.collateral_prompts, max_new_tokens=max_new_tokens)
            ref = []
            for p, a in zip(self.collateral_prompts, answers):
                p_ids = self.tok(chat_prompt(self.tok, p), add_special_tokens=False)["input_ids"]
                a_ids = self.tok(a, add_special_tokens=False)["input_ids"]
                x = torch.tensor([p_ids + a_ids], device=input_device(self.model))
                with torch.inference_mode():
                    lp = torch.log_softmax(self.model(input_ids=x, logits_to_keep=len(a_ids) + 1).logits[0, :-1].float(), -1)
                ref.append((x, len(p_ids), lp))
            self._coll_ref = (list(self.collateral_prompts), ref)
        kls = []
        for x, n_p, lp0 in self._coll_ref[1]:
            pos = {"all": "all", "prompt": slice(None, n_p)}.get(k["positions"], n_p - 1)
            with steer(self.model, k["vectors"], k["alpha"], "ablate" if k["mode"].startswith("ablate") else "add", pos), torch.inference_mode():
                lp = torch.log_softmax(self.model(input_ids=x, logits_to_keep=lp0.shape[0] + 1).logits[0, :-1].float(), -1)
            kls.append((lp0.exp() * (lp0 - lp)).sum(-1).mean().item())
        return float(np.mean(kls))

    # --- choosing conditions
    @staticmethod
    def best(res, max_repetition=0.25, min_length=0.5, min_fluency=4, max_collateral=1.5, tolerance=0.8):
        """Per mode, the condition (layer x strength) to look at: the most effective among the coherent ones.
        effect   amplify: concept presence minus the baseline's; suppress / ablate: the baseline's minus the condition's.
                 Judge presence (0-10) if the run was judged, else concept keywords per 100 words.
        coherent mean repetition <= max_repetition, mean length >= min_length x the baseline's, judge fluency
                 >= min_fluency (if judged), collateral <= max_collateral (if measured and given).
        Among coherent conditions with at least tolerance x the best effect, the least disruptive wins: lowest collateral
        if measured, else lowest repetition, then lowest strength. -> DataFrame, one row per condition, chosen ones flagged.
        Defaults from «platges» on Salamandra: fluent conditions had collateral KL <= ~0.6 (ablation ~0.005), garbled ones
        >= ~1.5, and the judge's fluency score missed some garbling that collateral caught; max_collateral=None disables."""
        judged = "presence" in res and res.presence.notna().any()
        eff_col = "presence" if judged else "keywords /100w"
        base = res[res["mode"] == "none"].set_index("prompt_id")
        assert len(base), "the run has no baseline condition"
        r = res[res["mode"] != "none"].copy()
        r["base_eff"] = r.prompt_id.map(base[eff_col]); r["length"] = r.words / r.prompt_id.map(base.words).clip(lower=1)
        r["effect"] = np.where(r["mode"] == "amplify", r[eff_col] - r.base_eff, r.base_eff - r[eff_col])
        agg = {c: "mean" for c in ["effect", "repetition", "length", "fluency", "collateral", "keyword_hits", "presence"] if c in r}
        t = r.groupby(["mode", "condition"], sort=False).agg({**agg, "layer": "first", "strength": "first"}).reset_index()
        ok = (t.repetition <= max_repetition) & (t.length >= min_length)
        if judged: ok &= t.fluency >= min_fluency
        if max_collateral is not None and "collateral" in t: ok &= t.collateral <= max_collateral
        t["coherent"], t["chosen"], t["note"] = ok, False, ""
        has_coll = "collateral" in t and t.collateral.notna().any()
        for m, g in t.groupby("mode", sort=False):
            cand = g[g.coherent]
            if len(cand) and cand.effect.max() > 0:
                cand = cand[cand.effect >= tolerance * cand.effect.max()]
                note = ""
            elif len(cand):
                note = "no coherent condition had an effect"
            else:
                cand, note = g.nsmallest(1, "repetition"), "no coherent condition: least repetitive shown"
            keys = (["collateral"] if has_coll else []) + ["repetition", "strength"]
            i = cand.sort_values(keys, na_position="last").index[0]
            t.loc[i, ["chosen", "note"]] = [True, note]
        t.attrs["effect_measure"] = eff_col
        return t

    # --- display
    @staticmethod
    def summary(res):
        cols = [x for x in ["keyword_hits", "keywords /100w", "sibling_hits", "presence", "fluency", "repetition", "collateral", "words"] if x in res and res[x].notna().any()]
        return res.groupby("condition", sort=False)[cols].mean()

    def show(self, res, c=None, prompt_id=None, min_width=420, best=False, **best_kw):
        """Cards per prompt: every condition, or with best=True only the baseline and, per mode, the condition chosen by
        cs.best(res, **best_kw) (most effective coherent layer x strength), after a table of the choice."""
        from IPython.display import display, HTML
        if best:
            t = self.best(res, **best_kw); ch = t[t.chosen]
            cols = [x for x in ["mode", "condition", "effect", "repetition", "length", "fluency", "collateral", "note"] if x in ch]
            n_coh = t.groupby("mode", sort=False).coherent.agg(lambda x: f"{x.sum()}/{len(x)}")
            display(HTML(f"<div style='font-family:{PALETTE['font']};font-size:13px;color:{PALETTE['ink2']};margin:6px 0'>"
                         f"Best condition per mode (effect = change in {t.attrs['effect_measure']} vs baseline, mean over prompts; "
                         f"coherent conditions per mode: {', '.join(f'{m} {v}' for m, v in n_coh.items())})</div>"))
            display(ch[cols].assign(**{"length": ch.length.map("{:.0%}".format)}).style.hide(axis="index").format(precision=2))
            res = res[(res["mode"] == "none") | res.condition.isin(ch.condition)]
        kw = word_rx(c.keywords) if c is not None else None
        if kw is None and len(res):
            slug = res.concept_slug.iloc[0] if "concept_slug" in res else slugify(res.concept.iloc[0]) + ("_v2" if res.get("recipe", pd.Series(["v1"])).iloc[0] == "v2" else "")
            kw = word_rx(json.loads((concept_dir(slug) / "keywords.json").read_text()))
        style = f"background:{PALETTE['blue']};border-radius:3px;padding:0 2px"
        for pid, g in res.groupby("prompt_id", sort=True):
            if prompt_id is not None and pid != prompt_id: continue
            cards = []
            for r in g.itertuples():
                meta = [f"concept words {r.keyword_hits}", f"{r.words} words"]
                if hasattr(r, "presence") and not pd.isna(r.presence): meta.append(f"judge: presence {r.presence:.0f}/10, fluency {r.fluency:.0f}/5")
                if r.repetition > 0.1: meta.append(f"repetition {r.repetition:.2f}")
                if hasattr(r, "collateral") and not pd.isna(r.collateral) and r.mode != "none": meta.append(f"collateral KL {r.collateral:.3f}")
                cards.append(card(r.condition, " · ".join(meta), highlight(r.output, [(kw, style)])))
            display(HTML(f"<div style='font-family:{PALETTE['font']};font-size:13px;color:{PALETTE['ink2']};margin:10px 0 4px'>"
                         f"«{html.escape(str(g.concept.iloc[0]))}» · prompt: <b style='color:{PALETTE['ink']}'>{html.escape(str(g.prompt.iloc[0]))}</b></div>"
                         + grid(cards, min_width)))
