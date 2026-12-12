"""Concept datasets. Every loader returns a DataFrame with one row per item: text, label, group (+ extras).
Items that form a contrastive pair share a group; vectors are mean differences over groups (see steerkit.vectors).

Registered: "4catac", "parliament", and every generated concept dataset in data/concepts/<name>/ as "concept_<name>".
"""
import itertools, json, re
import numpy as np
import pandas as pd
from .paths import DATA_DIR


def clean(s):
    """Remove annotation noise that is not part of the concept: stray whitespace, typographic apostrophes."""
    return " ".join(str(s).split()).replace("’", "'")


def _norm(s, ipa=False):
    s = s.lower().replace("’", "'")
    s = s.replace("|", " ") if ipa else re.sub(r"[^\w\s'·-]", " ", s)
    return " ".join(s.split())


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _divergence(strings):
    return np.mean([_edit_distance(a, b) / max(len(a), len(b), 1) for a, b in itertools.combinations(strings, 2)])


def load_4catac():
    """4catac: 160 parallel sentences in 4 accents. Sentences spelled identically in all four are dropped (150 remain)."""
    from huggingface_hub import hf_hub_download
    files = {"Balear": "Balearic", "Central": "Central", "Nord-Occ": "North-Western", "Val": "Valencian"}
    df = pd.concat({name: pd.read_csv(hf_hub_download("projecte-aina/4catac", f"Projecte BSC frases - {f}.tsv",
                                                      repo_type="dataset"), sep="\t") for f, name in files.items()}, axis=1)
    accents, rows = list(files.values()), []
    for sid, r in df.iterrows():
        if len({_norm(r[(a, "sentence")]) for a in accents}) == 1:
            continue
        text_div = _divergence([_norm(r[(a, "sentence")]) for a in accents])
        ipa_div = _divergence([_norm(r[(a, "transcription")], ipa=True) for a in accents])
        for a in accents:
            same = [b for b in accents if b != a and clean(r[(b, "sentence")]) == clean(r[(a, "sentence")])]
            rows.append(dict(text=clean(r[(a, "sentence")]), label=a, group=sid, ipa=r[(a, "transcription")],
                             text_div=text_div, ipa_div=ipa_div, same_text_as=",".join(same)))
    return pd.DataFrame(rows)


PARLIAMENT_MIN_SIM = 0.70          # content-match threshold (see parliament_pairs.py)
PARLIAMENT_EXCLUDE_IDENTIFYING = True


def load_parliament(min_sim=None, exclude_identifying=None):
    """Content-matched pairs: a Corts Valencianes transcript (Valencian) and its nearest ParlamentParla transcript
    (Central) by sentence embedding, one-to-one. Built by parliament_pairs.py. The pair shares topic, not wording."""
    min_sim = PARLIAMENT_MIN_SIM if min_sim is None else min_sim
    excl = PARLIAMENT_EXCLUDE_IDENTIFYING if exclude_identifying is None else exclude_identifying
    pairs = pd.read_csv(DATA_DIR / "parliament" / "pairs.csv")
    pairs = pairs[pairs.sim >= min_sim]
    if excl: pairs = pairs[~pairs.identifying]
    pairs = pairs.reset_index(drop=True)
    rows = [dict(text=clean(t), label=lab, group=g, sim=r.sim, same_text_as="")
            for g, r in enumerate(pairs.itertuples()) for lab, t in (("Valencian", r.valencian), ("Central", r.central))]
    return pd.DataFrame(rows)


def concept_dir(name):
    return DATA_DIR / "concepts" / name


def load_concept(name):
    """A generated concept dataset (steerkit.concepts). Labels "with" / "without"; group = the sentence.
    v1 (one rewrite per sentence): stratum "single". v2: one "with" item per sentence and one "without" item per kept
    rewrite, with its stratum (sibling / far / generic)."""
    pairs = pd.read_csv(concept_dir(name) / "pairs.csv", keep_default_na=False)
    pairs = pairs[pairs.ok].reset_index(drop=True)
    if "stratum" not in pairs:
        rows = [dict(text=clean(t), label=lab, group=g, stratum="single", same_text_as="")
                for g, r in enumerate(pairs.itertuples()) for lab, t in (("with", r.with_concept), ("without", r.without_concept))]
        return pd.DataFrame(rows)
    rows = []
    for g, (pid, p) in enumerate(pairs.groupby("pair_id", sort=False)):
        rows.append(dict(text=clean(p.with_concept.iloc[0]), label="with", group=g, stratum="", same_text_as=""))
        rows += [dict(text=clean(r.without_concept), label="without", group=g, stratum=r.stratum, same_text_as="") for r in p.itertuples()]
    return pd.DataFrame(rows)


# poolings: which token poolings to store; batch_size: items per forward pass (1 = exactly as originally extracted)
DATASETS = {
    "4catac": dict(load=load_4catac, reference="Central"),
    "parliament": dict(load=load_parliament, reference="Central", poolings=("mean",), batch_size=16),
}


def dataset_spec(name):
    if name in DATASETS: return DATASETS[name]
    if name.startswith("concept_"):
        c = name.removeprefix("concept_")
        return dict(load=lambda: load_concept(c), reference="without", poolings=("mean",), batch_size=16)
    raise KeyError(f"unknown dataset {name!r}: one of {list(DATASETS)} or concept_<name>")
