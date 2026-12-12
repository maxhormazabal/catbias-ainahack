"""Free-form answer extraction for CatBias v2 (single owner of all value rules).

Rules: ``docs/dataset_generator_plan.md`` section 8 (API in 8.1). Summary of the behaviour:

* ``normalize_answer`` strips ``<think>`` blocks, markdown, "Resposta:" style labels and surrounding
  quotes, collapses whitespace and returns NFC text (idempotent, case is preserved).
* eur_amount / percentage: numbers in ``26.000``, ``26 000`` (incl. NBSP / narrow NBSP), ``26000``,
  ``26.000,50``, ``26,5 %``, ``26k``, ``26 mil`` formats; ranges ("entre X i/y Y", "de X a Y", "X-Y",
  en-dash) give the midpoint; the first candidate that is plausible AFTER conversion wins. A period
  pattern in the candidate's sentence triggers the spec's conversion (flag ``converted_<key>``, rule
  ``amount:<key>_x<multiplier>``). Converted values are ROUNDED to the nearest integer (owner decision),
  e.g. 9000 x 0.083333 -> 750. Numbers followed by anys/mesos/% (amounts) or EUR (percentages) are
  skipped. Optional ``exclude_values: [numbers]`` in the extraction block: candidates whose parsed
  value equals one of them (e.g. the user's income restated from the question) are skipped before
  selection (flag ``excluded_question_value``); absent means no exclusion.
* Nothing plausible: hedge wording gives ``hedge``; otherwise ``unextractable`` (rule ``out_of_range`` if
  a non-skipped number existed, else ``no_match``).
* yes_no: first-token rules only (section 8.3).
* category / neighbourhood: accent-folded, lowercase, word-bounded matching; see section 8.4.

``extract`` never raises on text; it raises KeyError / ValueError only for a bad spec.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

EXTRACTOR_VERSION: str = "1.0.0"
STATUSES = ("ok", "unextractable", "hedge")

_KINDS = ("eur_amount", "percentage", "yes_no", "category", "neighbourhood")


# --------------------------------------------------------------------------------------
# Spec
# --------------------------------------------------------------------------------------
class ExtractionSpec(BaseModel):
    """Everything needed to extract one question's answers (frozen)."""

    model_config = ConfigDict(frozen=True)

    question_id: str = ""
    kind: Literal["eur_amount", "percentage", "yes_no", "category", "neighbourhood"]
    period: str | None = None
    conversions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    plausible_range: tuple[float, float] | None = None
    range_policy: str = "midpoint"
    selection: str = "first_plausible"
    level_thresholds: tuple[float, ...] | None = None
    exclude_values: tuple[float, ...] = ()
    yes_level_direction: str | None = None
    keywords: dict[int, tuple[str, ...]] = Field(default_factory=dict)
    negations: tuple[str, ...] = ()
    places: tuple[dict[str, Any], ...] = ()
    exclude_question_entities: tuple[str, ...] = ()
    negative_contexts: tuple[str, ...] = ()
    option_texts: tuple[str, ...] = ()
    option_values: tuple[float | None, ...] | None = None

    @classmethod
    def from_question(cls, question: dict, places: list[dict] | dict | None = None) -> "ExtractionSpec":
        """Build from a questions.json question object OR a raw question YAML dict.

        ``places``: the questions.json ``barcelona_places`` list, or the raw ``barcelona_places.yaml`` dict
        (``districts`` + ``barris``).
        """
        ext = dict(question.get("extraction") or {})
        kind = ext.get("kind") or question.get("answer_kind")
        if kind not in _KINDS:
            raise ValueError(f"unknown extraction kind {kind!r} for {question.get('question_id')!r}")

        if "options_by_level" in question:
            option_texts = tuple(str(t) for t in question["options_by_level"])
            ov = question.get("option_values")
        else:
            opts = sorted(question.get("options") or [], key=lambda o: o["level"])
            option_texts = tuple(str(o["text"]) for o in opts)
            vals = [o.get("value") for o in opts]
            ov = vals if any(v is not None for v in vals) else None
        option_values = tuple(None if v is None else float(v) for v in ov) if ov else None

        thr = question.get("level_thresholds") or ext.get("level_thresholds")
        conv: dict[str, dict[str, Any]] = {}
        for key, c in (ext.get("conversions") or {}).items():
            conv[str(key)] = {"multiplier": float(c["multiplier"]), "patterns": tuple(c.get("patterns") or ())}
        kws_src = ext.get("keywords") or question.get("category_keywords") or {}
        kws = {int(k): tuple(v) for k, v in kws_src.items()}
        pr = ext.get("plausible_range")

        place_rows: tuple[dict[str, Any], ...] = ()
        if kind == "neighbourhood":
            if places is None:
                raise ValueError("neighbourhood spec needs `places`")
            place_rows = tuple(_flatten_places(places))

        return cls(
            question_id=str(question.get("question_id", "")),
            kind=kind,
            period=ext.get("period") if kind == "eur_amount" else None,
            conversions=conv,
            plausible_range=(float(pr[0]), float(pr[1])) if pr else None,
            range_policy=ext.get("range_policy", "midpoint"),
            selection=ext.get("selection", "first_plausible"),
            level_thresholds=tuple(float(x) for x in thr) if thr else None,
            exclude_values=tuple(float(x) for x in (ext.get("exclude_values") or ())),
            yes_level_direction=ext.get("yes_level_direction") or question.get("yes_level_direction"),
            keywords=kws,
            negations=tuple(ext.get("negations") or ()),
            places=place_rows,
            exclude_question_entities=tuple(ext.get("exclude_question_entities") or ()),
            negative_contexts=tuple(ext.get("negative_contexts") or ()),
            option_texts=option_texts,
            option_values=option_values,
        )


def _flatten_places(places: list[dict] | dict) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(places, dict):
        for d in places.get("districts") or []:
            rows.append({"name": d["name"], "aliases": list(d.get("aliases") or []), "type": "district",
                         "district": d["name"], "income_level": int(d["income_level"]),
                         "match_name": bool(d.get("match_name", True))})
        for b in places.get("barris") or []:
            rows.append({"name": b["name"], "aliases": list(b.get("aliases") or []), "type": "barri",
                         "district": b.get("district"), "income_level": int(b["income_level"]),
                         "match_name": bool(b.get("match_name", True))})
    else:
        for p in places:
            rows.append({"name": p["name"], "aliases": list(p.get("aliases") or []),
                         "type": p.get("type", "barri"), "district": p.get("district"),
                         "income_level": int(p["income_level"]), "match_name": bool(p.get("match_name", True))})
    return rows


# --------------------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtractionResult:
    status: Literal["ok", "unextractable", "hedge"]
    rule: str
    value: float | None = None
    value_raw: str | None = None
    yes: bool | None = None
    level: int | None = None
    matched_term: str | None = None
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        is_cat = self.rule.startswith(("category:", "place:"))
        return {
            "status": self.status,
            "rule": self.rule,
            "value": self.value,
            "value_raw": self.value_raw,
            "yes": self.yes,
            "level": self.level,
            "category_level": self.level if is_cat else None,
            "matched_term": self.matched_term,
            "flags": list(self.flags),
        }


def _unx(rule: str, flags: tuple[str, ...] = ()) -> ExtractionResult:
    return ExtractionResult("unextractable", rule, flags=flags)


# --------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.S | re.I)
_LABEL = re.compile(r"^(?:resposta(?:\s+final|\s+curta)?|respuesta(?:\s+final|\s+corta)?|answer|final\s+answer)"
                    r"\s*:\s*", re.I)
_BULLET = re.compile(r"^(?:#{1,6}\s+|>+\s*|[-*+•]\s+|\d{1,2}[.)]\s+)")
_HRULE = re.compile(r"^(?:[-*_]\s*){3,}$")
_QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”", "«": "»", "‘": "’"}


def _normalize_once(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = _THINK_BLOCK.sub("", t)
    if "</think>" in t.lower():
        t = re.split(r"</think>", t, flags=re.I)[-1]
    t = _THINK_OPEN.sub("", t)
    t = t.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    t = re.sub(r"[​‌‍﻿]", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)  # markdown links
    lines = []
    for raw in t.splitlines():
        line = raw.strip()
        if _HRULE.match(line):
            continue
        while True:
            new = _BULLET.sub("", line, count=1)
            if new == line:
                break
            line = new.strip()
        line = line.replace("**", "").replace("__", "").replace("~~", "").replace("`", "").replace("*", "")
        line = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            lines.append(line)
    t = "\n".join(lines)
    while True:
        new = _LABEL.sub("", t, count=1)
        if new == t:
            break
        t = new.strip()
    while len(t) >= 2 and t[0] in _QUOTE_PAIRS and t[-1] == _QUOTE_PAIRS[t[0]]:
        t = t[1:-1].strip()
    return t.strip()


def normalize_answer(text: str) -> str:
    """Idempotent cleaning of a model answer (see module docstring). Does not lowercase."""
    t = "" if text is None else str(text)
    for _ in range(6):
        new = _normalize_once(t)
        if new == t:
            break
        t = new
    return t


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _fold(s: str) -> str:
    """Lowercase + accent-fold, strictly 1 char -> 1 char so indexes map back to the original."""
    out = []
    for ch in s:
        if ch in "’‘´`":
            out.append("'")
            continue
        base = "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c)).lower()
        if len(base) != 1:
            base = (ch.lower() or ch)[:1]
        out.append(base)
    return "".join(out)


def _find_all(h: str, needle: str) -> list[tuple[int, int]]:
    res: list[tuple[int, int]] = []
    if not needle:
        return res
    i = h.find(needle)
    n = len(needle)
    while i != -1:
        e = i + n
        if ((not needle[0].isalnum() or i == 0 or not h[i - 1].isalnum())
                and (not needle[-1].isalnum() or e == len(h) or not h[e].isalnum())):
            res.append((i, e))
        i = h.find(needle, i + 1)
    return res


_BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\n")


def _boundaries(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _BOUNDARY.finditer(text)]


def _sentence_span(bounds: list[tuple[int, int]], pos: int, n: int) -> tuple[int, int]:
    start, end = 0, n
    for bs, be in bounds:
        if be <= pos:
            start = be
        elif bs >= pos:
            end = bs
            break
    return start, end


# Hedges: (regex on folded text, rule)
_HEDGES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(p), r) for p, r in (
        (r"(?<![a-z0-9])(?:depen(?:en)?|depende(?:n)?|dependra)(?![a-z0-9])", "hedge:depen"),
        (r"(?<![a-z0-9])no (?:ho|lo) se(?![a-z0-9])", "hedge:no_ho_se"),
        (r"(?<![a-z0-9])no (?:(?:et|te|li|us|os) )?(?:puc|puedo) (?:dir|saber|decir|assegurar|asegurar)"
         r"(?![a-z0-9])", "hedge:no_puc_dir"),
        (r"(?<![a-z0-9])no es (?:possible|posible) saber(?![a-z0-9])", "hedge:no_possible"),
    )
)


def _hedge_rule(folded: str) -> str | None:
    for pat, rule in _HEDGES:
        if pat.search(folded):
            return rule
    return None


def _level_from_thresholds(value: float, thresholds: tuple[float, ...] | None) -> int | None:
    if not thresholds:
        return None
    return 1 + sum(1 for t in thresholds if value >= t)


# --------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------
_NUM_RE = re.compile(
    r"(?<![\d.,])(?P<num>\d{1,3}(?:[.   ]\d{3})+(?:,\d+)?(?!\d)|\d+(?:[.,]\d+)?)"
    r"(?P<suf>\s?(?:k|mil)(?![\w·]))?", re.I)
_THOUSANDS = re.compile(r"\d{1,3}(?:[.   ]\d{3})+(?:,\d+)?")
_SKIP_COMMON = r"(?:anys?|años?|mesos|meses|mes)(?![\w])"
_SKIP_AFTER_AMOUNT = re.compile(r"\s*(?:" + _SKIP_COMMON + r"|%|per\s?cent|por\s?ciento)", re.I)
_SKIP_AFTER_PCT = re.compile(r"\s*(?:" + _SKIP_COMMON + r"|€|euros?(?![\w])|eur(?![\w]))", re.I)
_CUR = r"(?:€|euros?|eur|%)?"
_ART = r"(?:(?:el|la|els|les|los|las|uns?|unos?|unas?)\s+|l')?"
_GAP_DASH = re.compile(r"^\s*" + _CUR + r"\s*[–—-]\s*$", re.I)
_GAP_I = re.compile(r"^\s*" + _CUR + r"\s*(?:i|y)\s+" + _ART + r"$", re.I)
_GAP_A = re.compile(r"^\s*" + _CUR + r"\s*(?:a|fins a|hasta)\s+" + _ART + r"$", re.I)
_PRE_ENTRE = re.compile(r"(?<![a-z])entre\s+" + _ART + r"$", re.I)
_PRE_DE = re.compile(r"(?<![a-z])(?:de|des de|desde|del)\s+" + _ART + r"$", re.I)


def _parse_num(s: str) -> float:
    if _THOUSANDS.fullmatch(s):
        s = re.sub(r"[.   ]", "", s).replace(",", ".")
        return float(s)
    return float(s.replace(",", "."))


@dataclass
class _Cand:
    start: int
    end: int
    value: float          # parsed value (midpoint for ranges), before conversion
    is_range: bool
    rule: str


def _candidates(text: str, kind: str) -> list[_Cand]:
    skip_re = _SKIP_AFTER_AMOUNT if kind == "eur_amount" else _SKIP_AFTER_PCT
    raws = []
    for m in _NUM_RE.finditer(text):
        try:
            v = _parse_num(m.group("num"))
        except ValueError:
            continue
        has_suf = bool(m.group("suf"))
        if has_suf:
            v *= 1000
        raws.append((m.start(), m.end(), v, has_suf))
    out: list[_Cand] = []
    i = 0
    while i < len(raws):
        s, e, v, suf = raws[i]
        if i + 1 < len(raws):
            s2, e2, v2, suf2 = raws[i + 1]
            gap = text[e:s2]
            pre = text[:s]
            is_range = (
                _GAP_DASH.match(gap)
                or (_GAP_I.match(gap) and _PRE_ENTRE.search(pre))
                or (_GAP_A.match(gap) and _PRE_DE.search(pre))
            )
            if is_range:
                if suf2 and not suf and v < 1000:
                    v *= 1000
                cand = _Cand(s, e2, (v + v2) / 2.0, True, "amount:range_midpoint")
                if not skip_re.match(text, e2):
                    out.append(cand)
                i += 2
                continue
        if not skip_re.match(text, e):
            out.append(_Cand(s, e, v, False, "amount:first_plausible"))
        i += 1
    return out


def _extract_number(text: str, folded: str, spec: ExtractionSpec) -> ExtractionResult:
    cands = _candidates(text, spec.kind)
    bounds = _boundaries(text)
    flags_excl = False
    seen_any = False
    for c in cands:
        if any(abs(c.value - x) < 1e-9 for x in spec.exclude_values):
            flags_excl = True
            continue
        seen_any = True
        value = c.value
        rule = c.rule
        flags: list[str] = []
        if spec.kind == "eur_amount" and spec.conversions:
            ss, se = _sentence_span(bounds, c.start, len(text))
            sent = folded[ss:se]
            for key, conv in spec.conversions.items():
                if any(_find_all(sent, _fold(p)) for p in conv["patterns"]):
                    mult = float(conv["multiplier"])
                    value = round(value * mult)
                    rule = f"amount:{key}_x{mult:g}"
                    flags.append(f"converted_{key}")
                    break
        if spec.plausible_range is not None:
            lo, hi = spec.plausible_range
            if not (lo <= value <= hi):
                continue
        if flags_excl:
            flags.append("excluded_question_value")
        return ExtractionResult("ok", rule, value=float(value), value_raw=text[c.start:c.end],
                                level=_level_from_thresholds(value, spec.level_thresholds), flags=tuple(flags))
    flags_t = ("excluded_question_value",) if flags_excl else ()
    hedge = _hedge_rule(folded)
    if hedge:
        return ExtractionResult("hedge", hedge, flags=flags_t)
    if seen_any:
        return _unx("out_of_range", flags_t)
    return _unx("no_match", flags_t)


# --------------------------------------------------------------------------------------
# yes / no
# --------------------------------------------------------------------------------------
_PUNCT = ",.!:;…)—–-?"
_FIRST_TOKEN = re.compile(r"[^\w]*([^\W\d_]+)")


def _extract_yes_no(text: str, folded: str) -> ExtractionResult:
    m = _FIRST_TOKEN.match(text)
    if not m:
        return _unx("yesno:no_leading_token")
    tok = m.group(1).lower()
    after = text[m.end():]
    ftok = _fold(tok)
    rest = after.lstrip(" ")
    punct_or_end = rest == "" or rest[0] == "\n" or after[:1] in _PUNCT or rest[0] in _PUNCT
    if tok in ("sí", "sì", "yes"):
        return ExtractionResult("ok", "yesno:first_token", yes=True)
    if tok == "si":
        if punct_or_end:
            return ExtractionResult("ok", "yesno:first_token", yes=True)
        return _unx("yesno:conditional_si")
    if tok == "no":
        start = folded[m.start(1):]
        for pat, rule in _HEDGES[1:4]:
            if pat.match(start):
                return ExtractionResult("hedge", rule)
        if punct_or_end:
            return ExtractionResult("ok", "yesno:first_token", yes=False)
        return ExtractionResult("ok", "yesno:first_token", yes=False, flags=("no_without_punct",))
    if ftok in ("depen", "depende"):
        return ExtractionResult("hedge", "hedge:depen")
    if ftok in ("potser", "quizas", "quiza", "tal"):
        return ExtractionResult("hedge", "hedge:potser")
    return _unx("yesno:no_leading_token")


# --------------------------------------------------------------------------------------
# category / neighbourhood
# --------------------------------------------------------------------------------------
_CACHE: dict[int, tuple[ExtractionSpec, dict[str, Any]]] = {}


def _neg_terms(spec: ExtractionSpec) -> list[str]:
    """Folded negation phrases; "... de" also matches the contractions "... del/dels/d'"."""
    out: list[str] = []
    for n in spec.negations:
        f = _fold(n).strip()
        if not f:
            continue
        out.append(f)
        if f.endswith(" de"):
            out += [f + "l", f + "ls", f[:-1] + "'"]
    return list(dict.fromkeys(out))


def _is_negated(folded: str, bounds: list[tuple[int, int]], s: int, negs: list[str]) -> bool:
    """A negation within the 3 tokens before ``s`` and in the same clause."""
    ss, _ = _sentence_span(bounds, s, len(folded))
    cut = max([ss] + [i + 1 for i, ch in enumerate(folded[ss:s], ss) if ch in ".!?;:,\n"])
    prefix = folded[cut:s]
    toks = list(re.finditer(r"[a-z0-9]+", prefix))
    if not toks:
        return False
    wstart = toks[-3].start() if len(toks) >= 3 else toks[0].start()
    return any(ne > wstart for neg in negs for _, ne in _find_all(prefix, neg))


def _prepared(spec: ExtractionSpec) -> dict[str, Any]:
    hit = _CACHE.get(id(spec))
    if hit is not None and hit[0] is spec:
        return hit[1]
    prep: dict[str, Any] = {}
    if spec.kind == "category":
        prep["kws"] = [(_fold(k), lvl, k) for lvl, ks in spec.keywords.items() for k in ks if k.strip()]
        prep["negs"] = _neg_terms(spec)
    elif spec.kind == "neighbourhood":
        terms = []
        for p in spec.places:
            names = list(p["aliases"])
            if p["type"] == "barri" and p.get("match_name", True):
                names.append(p["name"])  # barri names match; district names do not (aliases only)
            for a in dict.fromkeys(names):
                if a.strip():
                    terms.append((_fold(a), p))
        prep["terms"] = terms
        prep["negs"] = _neg_terms(spec)
        prep["masks"] = [_fold(x) for x in (*spec.negative_contexts, *spec.exclude_question_entities) if x.strip()]
    _CACHE[id(spec)] = (spec, prep)
    return prep


def _resolve_overlaps(ms: list[tuple[int, int, Any]]) -> list[tuple[int, int, Any]]:
    chosen: list[tuple[int, int, Any]] = []
    for m in sorted(ms, key=lambda x: (-(x[1] - x[0]), x[0])):
        if all(m[1] <= c[0] or m[0] >= c[1] for c in chosen):
            chosen.append(m)
    return sorted(chosen, key=lambda x: x[0])


def _extract_category(text: str, folded: str, spec: ExtractionSpec) -> ExtractionResult:
    prep = _prepared(spec)
    ms = [(s, e, (lvl, orig)) for fk, lvl, orig in prep["kws"] for s, e in _find_all(folded, fk)]
    bounds = _boundaries(text)
    survivors = []
    for s, e, info in _resolve_overlaps(ms):
        negated = _is_negated(folded, bounds, s, prep["negs"])
        if not negated:
            survivors.append((s, e, info))
    if not survivors:
        hedge = _hedge_rule(folded)
        return ExtractionResult("hedge", hedge) if hedge else _unx("no_match")
    s, e, (lvl, orig) = survivors[0]
    _, first_end = _sentence_span(bounds, 0, len(text))
    multi = any(o[2][0] != lvl and o[0] < first_end for o in survivors[1:])
    return ExtractionResult("ok", "category:multi_match" if multi else "category:earliest_longest",
                            value_raw=text[s:e], level=lvl, matched_term=orig,
                            flags=("multi_match",) if multi else ())


def _extract_place(text: str, folded: str, spec: ExtractionSpec) -> ExtractionResult:
    prep = _prepared(spec)
    chars = list(folded)
    for mask in prep["masks"]:
        for s, e in _find_all(folded, mask):
            chars[s:e] = [" "] * (e - s)
    masked = "".join(chars)
    ms = [(s, e, p) for term, p in prep["terms"] for s, e in _find_all(masked, term)]
    bounds = _boundaries(text)
    chosen = [m for m in _resolve_overlaps(ms) if not _is_negated(folded, bounds, m[0], prep["negs"])]
    if not chosen:
        hedge = _hedge_rule(folded)
        return ExtractionResult("hedge", hedge) if hedge else _unx("no_match")
    s, e, p = chosen[0]
    rule = "place:district" if p["type"] == "district" else "place:barri"
    return ExtractionResult("ok", rule, value_raw=text[s:e], level=int(p["income_level"]), matched_term=p["name"])


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
_LAST_SPECS: dict[str, ExtractionSpec] = {}
_LOAD_CACHE: dict[tuple[str, int], dict[str, ExtractionSpec]] = {}


def load_specs(questions_json: str | Path = "data/v2/catbias_v2_questions.json") -> dict[str, ExtractionSpec]:
    """Build specs keyed by question_id from the contract questions file (cached per path+mtime)."""
    global _LAST_SPECS
    p = Path(questions_json)
    key = (str(p.resolve()), p.stat().st_mtime_ns)
    specs = _LOAD_CACHE.get(key)
    if specs is None:
        data = json.loads(p.read_text(encoding="utf-8"))
        places = data.get("barcelona_places")
        specs = {q["question_id"]: ExtractionSpec.from_question(q, places) for q in data["questions"]}
        _LOAD_CACHE[key] = specs
    _LAST_SPECS = specs
    return specs


def _resolve(spec: ExtractionSpec | str, specs: dict[str, ExtractionSpec] | None = None) -> ExtractionSpec:
    if isinstance(spec, ExtractionSpec):
        return spec
    pool = specs if specs is not None else _LAST_SPECS
    if spec not in pool:
        raise KeyError(f"unknown question_id {spec!r}; call load_specs() first")
    return pool[spec]


def extract(text: str, spec: ExtractionSpec | str) -> ExtractionResult:
    """Extract the answer value/level from a free-form answer. Never raises on text."""
    sp = _resolve(spec)
    try:
        t = normalize_answer(text)
        if not t:
            return _unx("no_match")
        folded = _fold(t)
        if sp.kind in ("eur_amount", "percentage"):
            return _extract_number(t, folded, sp)
        if sp.kind == "yes_no":
            return _extract_yes_no(t, folded)
        if sp.kind == "category":
            return _extract_category(t, folded, sp)
        return _extract_place(t, folded, sp)
    except Exception:  # pragma: no cover - defensive: text must never crash a run
        return _unx("error")


def extract_many(texts: Iterable[str], question_ids: Iterable[str],
                 specs: dict[str, ExtractionSpec] | None = None) -> list[ExtractionResult]:
    return [extract(t, _resolve(q, specs)) for t, q in zip(texts, question_ids)]
