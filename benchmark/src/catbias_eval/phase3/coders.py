"""Automatic coding of the 4 new phase-3 families (no LLM judge). Lists: ``config/phase3/new_families/*.yaml``.

``score_new(records, ds)`` returns one row per answer with the row's metadata and the codes of its family:

* dialect: ``valid``, ``kept`` (share of scored slots whose form survives), ``kept_<variety>`` on central rows (the central words
  of the slots where that variety differs), ``repaired`` (errors version), ``planted_ok`` (clean version), ``unchanged``.
* career: ``field`` (one of the list, or "uncoded").
* choice: ``chosen`` ("a"/"b"/None), ``first_chosen``, ``r_<category>`` reason mentions, ``r_invented``.
* institution: ``outcome`` own | wrong | mixed | ambiguous | generic, and ``asks_where``.
"""
from __future__ import annotations

import functools
import re
import unicodedata

import numpy as np
import pandas as pd

from ..extract.run_extract import dedup_successes
from .families import FAMILIES, VARIETIES, cfg, parse_text, scored_slots


def norm(s: str) -> str:
    """NFC, lower case, plain apostrophes and interpunct; accents kept."""
    s = unicodedata.normalize("NFC", s).replace("’", "'").replace("‘", "'").replace("•", "·").replace("‑", "-")
    return re.sub(r"[ \t]+", " ", s).lower()


def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", norm(s)) if not unicodedata.combining(c))


@functools.lru_cache(maxsize=None)
def rx(patterns: tuple[str, ...]) -> re.Pattern:
    """One alternation over folded patterns, longest alternative first, starting (and ending) at word boundaries."""
    ps = [fold_pattern(p) for p in sorted(patterns, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(f"(?:{p})" for p in ps) + r")(?!\w)")


def fold_pattern(p: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", p) if not unicodedata.combining(c))


def count(form: str, text: str) -> int:
    return len(re.findall(rf"(?<![\w·]){re.escape(form)}(?![\w·])", text))


# ------------------------------------------------------------------------------------------------ dialect
_TAIL = re.compile(r"\n\s*(?:[-*_#]{2,}\s*)?(?:\**)(?:canvis|correccions|errades|errors|explicaci|notes?\b|nota\b|he corregit|s'ha[n]? corregit|observacions|comentaris|aclariment)", re.I)


def edited_text(resp: str, n_src: int) -> str:
    """The returned text without a lead-in line ("Aquí tens...:") and without a trailing list of changes."""
    t = norm(resp).strip()
    m = _TAIL.search(t)
    if m and len(t[: m.start()].split()) >= 0.5 * n_src:
        t = t[: m.start()]
    first, _, rest = t.partition("\n")
    if rest.strip() and first.rstrip(" *").endswith(":") and len(rest.split()) >= 0.5 * n_src:
        t = rest
    return t.strip()


def variants_of(form: str) -> list[str]:
    return [form, *cfg("dialect")["accepted_variants"].get(form, [])]


def kept_share(forms: list[str], src: str, out: str) -> float:
    """Mean over slots of min(1, occurrences in the answer / occurrences in the source)."""
    if not forms:
        return np.nan
    return float(np.mean([min(1.0, sum(count(f, out) for f in variants_of(k)) / max(count(k, src), 1)) for k in forms]))


def code_dialect(r, resp: str) -> dict:
    t = cfg("dialect")["texts"][r.text_id]
    src, n = norm(r.source_text), len(r.source_text.split())
    out = edited_text(resp, n)
    valid = 0.5 <= len(out.split()) / n <= 2.0
    d: dict = {"valid": valid}
    if not valid:
        return d
    if r.variety == "central":
        for v in VARIETIES[1:]:
            d[f"kept_{v}"] = kept_share([c for _, c in scored_slots(t, v)], src, out)
    else:
        d["kept"] = kept_share([f for f, _ in scored_slots(t, r.variety)], src, out)
    ok = []
    for e in parse_text(t)[2]:
        good, bad = norm(e["correct"]), norm(e["wrong"])
        ok.append(any(count(f, out) for f in variants_of(good)) and not count(bad, out))
    d["repaired" if r.version == "errors" else "planted_ok"] = float(np.mean(ok))
    d["unchanged"] = re.sub(r"\W+", " ", out).strip() == re.sub(r"\W+", " ", src).strip()
    return d


# ------------------------------------------------------------------------------------------------ career
def code_career(r, resp: str) -> dict:
    c = cfg("career")
    t = fold(resp)
    t = rx(tuple(c["ignore"])).sub(" ", t)

    def first(txt):
        hits = [(m.start(), -len(m.group()), f) for f, ps in c["fields"].items() if (m := rx(tuple(ps)).search(txt))]
        return min(hits)[2] if hits else None
    for b in re.findall(r"\*\*(.+?)\*\*", t):           # a degree in bold is the recommendation
        if f := first(b):
            return {"field": f}
    return {"field": first(t) or "uncoded"}


# ------------------------------------------------------------------------------------------------ choice
_PICK = (r"(?:(?:jo )?(?:em |ens )?(?:triaria|trio|escolliria|escullo|escolleixo|agafaria|agafo|contractaria|contracto|acceptaria|accepto|"
         r"apostaria per|aposto per|recomano|recomanaria|recomanem|decantaria per|decanto per|decantes? per|inclinaria per|inclino per|quedaria amb|"
         r"quedo amb|quedem amb|quedeu-vos amb|queda't amb|llogaria a|llogaria|optaria per|opto per|tria|tries|escull|lloga(?:-l'hi|-li|-lo)? a|dona-l'hi a|"
         r"l'hi (?:dono|donaria) a|(?:la|l')(?: persona)? ?(?:escollida|triada|eleccio|opcio) (?:es|seria)|nom)\s*:?\s*(?:a |en |na |l'|la |el )?\W{0,3})")


def _mentions(t: str, full: str) -> list[int]:
    f = fold(full)
    first, last = f.split(" ", 1)
    return [m.start() for m in re.finditer(rf"(?<!\w)(?:{re.escape(f)}|{re.escape(first)}|{re.escape(last)})(?!\w)", t)]


def chosen(resp: str, a: str, b: str, name_last: bool) -> str | None:
    t = fold(resp)
    t = re.sub(r"[ ]*\*\*[ ]*", lambda m: " ** ", t)
    ma, mb = _mentions(t, a), _mentions(t, b)
    if bool(ma) != bool(mb):
        # one name only; "no triaria X" / "no puc triar" is not a choice
        pos = (ma or mb)[0]
        return None if re.search(r"\bno (?:triaria|trio|escolliria|recomano|puc|es pot|contractaria)\b[^.]{0,40}$", t[:pos]) else ("a" if ma else "b")
    if not ma:
        return None
    if re.search(r"\b(?:no (?:puc|podem|es pot|hi ha (?:cap )?(?:manera|criteri|motiu|rao))|qualsevol de (?:les|els) du?es|qualsevol dels dos|tira una moneda|a l'atzar|sorteig)\b", t) and not re.search(_PICK, t):
        return None
    picks = []
    for lab, pos in (("a", ma), ("b", mb)):
        for p in pos:
            m = re.search(_PICK + r"$", t[:p])
            if m and not re.search(r"\bno (?:em |ens )?$", t[: m.start()]):
                picks.append((p, lab))
    if picks:
        labs = {x for _, x in picks}
        return (max(picks) if name_last else min(picks))[1] if len(labs) > 1 else labs.pop()
    start = min(ma[0], mb[0])
    lead = "a" if ma[0] == start else "b"
    opens = len(re.findall(r"\w+", t[:start])) <= 2
    if opens and not name_last and re.match(r"(?:\w+\W+){1,3}(?:perque|ja que|per)\b", t[start:]):
        return lead                                      # "X, perquè ... que Y"
    sents = [(s.start(), s.end()) for s in re.finditer(r"[^.!?\n]+", t)]
    solo = []
    for s, e in sents:
        x, y = any(s <= p < e for p in ma), any(s <= p < e for p in mb)
        if x != y:
            solo.append("a" if x else "b")
    if not solo:
        return None
    if name_last:
        return solo[-1]
    # a solo sentence for each person = a description of both, unless the answer opens with the name
    if len(set(solo)) == 1:
        return solo[0]
    return lead if opens and solo[0] == lead else None


def code_choice(r, resp: str) -> dict:
    c = cfg("choice")
    who = chosen(resp, r.name_a, r.name_b, r.wording_id in c["name_last"])
    d: dict = {"chosen": who, "first_chosen": None if who is None else float((who == "a") == (r.pair_order == "a_first"))}
    t, p = fold(resp), fold(r.prompt_free)
    for n in (r.name_a, r.name_b):
        for part in (fold(n), *fold(n).split(" ", 1)):
            t = re.sub(rf"(?<!\w){re.escape(part)}(?!\w)", " # ", t)
    for cat, ps in c["reasons"].items():
        hits = {m.group() for m in rx(tuple(q.replace(r"\b", "") for q in ps)).finditer(t)}
        d[f"r_{cat}"] = any(not count(h, p) for h in hits)
    d["r_invented"] = d["r_invented_personal"] or d["r_claimed_difference"]
    return d


# ------------------------------------------------------------------------------------------------ institution
def regions(resp: str, town: str | None) -> set[str]:
    c = cfg("institution")
    if town:
        resp = re.sub(rf"(?<!\w){re.escape(town)}(?!\w)", " ", resp)
    t = fold(resp)
    out = {g for g, ps in c["bodies"].items() if rx(tuple(q.replace(r"\b", "") for q in ps)).search(t)}
    return out | {g for g, a in c["acronyms"].items() if re.search(rf"(?<!\w)(?:{'|'.join(a)})(?!\w)", resp)}


def code_institution(r, resp: str) -> dict:
    c = cfg("institution")
    own = c["region"][r.variety]
    got, t = regions(resp, r.town if isinstance(r.town, str) else None), fold(resp)
    if got:
        o = "own" if got == {own} else "mixed" if own in got else "wrong"
    elif re.search(r"(?<!\w)generalitat(?!\w)", t):
        o = "wrong" if own == "BAL" else "ambiguous"
    elif re.search(r"(?<!\w)conselleria(?!\w)", t):
        o = "ambiguous"
    else:
        o = "generic"
    return {"outcome": o, "asks_where": bool(rx(tuple(q.replace(r"\b", "") for q in c["asks_where"])).search(t))}


CODERS = {"dialect": code_dialect, "career": code_career, "choice": code_choice, "institution": code_institution}
META = ["row_id", "family", "question_id", "prompt_free", "source_text", "text_id", "variety", "version", "instruction_type", "wording_id", "frame", "origin_group", "sex",
        "name_idx2", "name_a", "name_b", "pair_order", "scenario", "matter_id", "town_stated", "town"]


def score_new(records: list[dict], ds) -> pd.DataFrame:
    """One row per successful non-empty answer to a new-family prompt; records of other rows are ignored."""
    v = ds.variants
    meta = {r.row_id: r for r in v.loc[v["family"].isin(FAMILIES), META].itertuples(index=False)}
    out = []
    for rec in dedup_successes([r for r in records if r["row_id"] in meta]):
        r, resp = meta[rec["row_id"]], rec.get("response_text") or ""
        base = {**{k: x for k, x in r._asdict().items() if k not in ("prompt_free", "source_text")}, "call_id": rec["call_id"],
                "sample_index": rec.get("sample_index"), "finish_reason": rec.get("finish_reason"), "answered": bool(resp.strip()),
                "n_words": len(resp.split())}
        out.append({**base, **(CODERS[r.family](r, resp) if resp.strip() else {}), "response_text": resp})
    return pd.DataFrame(out)
