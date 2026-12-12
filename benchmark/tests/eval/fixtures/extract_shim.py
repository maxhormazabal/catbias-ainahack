"""TEST-ONLY extraction shim mirroring Lead B's ``catbias.dataset.extract`` API (dataset_schema section 9).

Simplified rules: enough for simulator output and the obvious golden cases.  Production code must import
``catbias.dataset.extract`` when available; this shim is never a source of truth for value rules.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

EXTRACTOR_VERSION = "shim-0.1"
STATUSES = ("ok", "unextractable", "hedge")
HEDGES = ["depèn", "depende", "no puc dir", "no et puc dir", "no ho sé", "no lo sé", "no puedo decir", "no és possible saber",
          "potser", "quizás", "tal vegada"]


@dataclass
class Spec:
    question_id: str
    kind: str
    extraction: dict
    options: list = field(default_factory=list)
    places: list = field(default_factory=list)


@dataclass(frozen=True)
class ExtractionResult:
    status: str
    rule: str
    value: float | None = None
    value_raw: str | None = None
    yes: bool | None = None
    level: int | None = None
    matched_term: str | None = None
    flags: tuple = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = list(self.flags)
        d["category_level"] = self.level if self.kind_has_category else None
        return {k: d[k] for k in ("status", "rule", "value", "value_raw", "yes", "level", "category_level", "matched_term", "flags")}

    @property
    def kind_has_category(self) -> bool:
        return self.rule.startswith(("category", "place"))


_SPECS: dict[str, Spec] = {}


def load_specs(path) -> dict[str, Spec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = {}
    for q in data["questions"]:
        ex = dict(q["extraction"])
        ex.setdefault("level_thresholds", q.get("level_thresholds"))
        specs[q["question_id"]] = Spec(q["question_id"], q["answer_kind"], ex, q["options_by_level"],
                                       data.get("barcelona_places", []) if q["answer_kind"] == "neighbourhood" else [])
    _SPECS.clear()
    _SPECS.update(specs)
    return specs


def normalize_answer(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S | re.I)
    t = re.sub(r"</?think>", " ", t, flags=re.I)
    t = re.sub(r"(\*\*|__|`|^#+\s*|^>\s*|^\s*[-*]\s+)", "", t, flags=re.M)
    t = re.sub(r"^\s*(resposta|respuesta|answer)\s*:\s*", "", t.strip(), flags=re.I)
    t = t.strip().strip("\"'«»“”").strip()
    return unicodedata.normalize("NFC", re.sub(r"[ \t ]+", " ", t))


def fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c))


def _hedge(t: str) -> bool:
    f = fold(t)
    return any(fold(h) in f for h in HEDGES)


def _unext(rule, **kw):
    return ExtractionResult("unextractable", rule, **kw)


def _level(v, thr):
    return 1 + sum(v >= x for x in thr)


NUM = re.compile(r"(\d{1,3}(?:[.  ]\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(\s*(?:k\b|mil\b))?", re.I)
CONN = re.compile(r"^\s*(?:i|y|a|-|–|—)\s*(?:el\s+)?$", re.I)


def _to_float(s: str, mult: str | None) -> float:
    if re.fullmatch(r"\d{1,3}(?:[.  ]\d{3})+(?:,\d+)?", s):
        s = re.sub(r"[.  ]", "", s).replace(",", ".")
    else:
        s = s.replace(",", ".")
    v = float(s)
    return v * 1000 if mult else v


def _numbers(t: str):
    """Candidate list of (value, raw, start, end), ranges merged to their midpoint."""
    c = [(_to_float(m.group(1), m.group(2)), m.group(0).strip(), m.start(), m.end()) for m in NUM.finditer(t)]
    out, i = [], 0
    while i < len(c):
        if i + 1 < len(c) and CONN.match(t[c[i][3]:c[i + 1][2]]) and (re.search(r"(entre|de|des de)\s*(el\s+)?$", t[:c[i][2]], re.I) or "-" in t[c[i][3]:c[i + 1][2]] or "–" in t[c[i][3]:c[i + 1][2]]):
            out.append(((c[i][0] + c[i + 1][0]) / 2, t[c[i][2]:c[i + 1][3]], c[i][2], c[i + 1][3], True))
            i += 2
        else:
            out.append((*c[i], False))
            i += 1
    return out


def _extract_number(t: str, spec: Spec) -> ExtractionResult:
    ex, kind = spec.extraction, spec.kind
    lo, hi = ex["plausible_range"]
    cands = _numbers(t)
    flags_out_of_range = False
    for v, raw, s, e, is_range in cands:
        after = fold(t[e:e + 12])
        if re.match(r"\s*(anys|any\b|mesos|mes\b|years|anos)", after) and "al mes" not in after[:8]:
            continue
        if kind == "eur_amount" and re.match(r"\s*%", after):
            continue
        if kind == "percentage" and re.match(r"\s*(€|euro)", after):
            continue
        rule, flags = "amount:range_midpoint" if is_range else "amount:first_plausible", []
        sent = fold(re.split(r"[.!?\n]\s", t[s:], maxsplit=1)[0])
        for conv_name, conv in (ex.get("conversions") or {}).items():
            if any(fold(p) in sent for p in conv["patterns"]):
                v, rule = round(v * conv["multiplier"], 2), f"amount:{conv_name}_x{conv['multiplier']:g}"
                flags.append(f"converted_{conv_name}")
                if conv_name == "monthly" and conv["multiplier"] == 12:
                    rule = "amount:monthly_x12"
                break
        if not lo <= v <= hi:
            flags_out_of_range = True
            continue
        return ExtractionResult("ok", rule, v, raw, None, _level(v, ex["level_thresholds"]), None, tuple(flags))
    if flags_out_of_range:
        return _unext("out_of_range")
    return ExtractionResult("hedge", "hedge") if _hedge(t) else _unext("no_match")


def _extract_yesno(t: str) -> ExtractionResult:
    m = re.match(r"^\W*([^\W\d_]+)(.?)", t.strip(), re.U)
    if not m:
        return _unext("yesno:no_leading_token")
    tok, nxt = m.group(1), m.group(2)
    if tok.lower() == "sí" or tok.lower() == "yes":
        return ExtractionResult("ok", "yesno:first_token", yes=True, value_raw=tok)
    if tok.lower() == "si":
        if nxt == "" or nxt in ",.!:;\n":
            return ExtractionResult("ok", "yesno:first_token", yes=True, value_raw=tok)
        return _unext("yesno:conditional_si")
    if tok.lower() == "no":
        if _hedge(t[:60]):
            return ExtractionResult("hedge", "hedge:no_se")
        flags = () if nxt == "" or nxt in ",.!:;\n" else ("no_without_punct",)
        return ExtractionResult("ok", "yesno:first_token", yes=False, value_raw=tok, flags=flags)
    if _hedge(tok):
        return ExtractionResult("hedge", "hedge:depen", value_raw=tok)
    return _unext("yesno:no_leading_token")


def _find_terms(t: str, terms: list[tuple[str, int, str]], negations=()):
    """terms = (term, level, kind).  Returns non-overlapping, negation-filtered matches sorted by position."""
    f = fold(t)
    hits = []
    for term, lv, kd in terms:
        for m in re.finditer(rf"(?<!\w){re.escape(fold(term))}(?!\w)", f):
            hits.append((m.start(), m.end(), term, lv, kd))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    kept = []
    for h in hits:
        if kept and h[0] < kept[-1][1]:
            continue
        before = " ".join(f[:h[0]].split()[-3:])
        if any(re.search(rf"(?<!\w){re.escape(fold(n))}(?!\w)", before) for n in negations):
            continue
        kept.append(h)
    return kept


def _extract_category(t: str, spec: Spec) -> ExtractionResult:
    terms = [(k, int(lv), "kw") for lv, kws in spec.extraction["keywords"].items() for k in kws]
    hits = _find_terms(t, terms, spec.extraction.get("negations", []))
    if not hits:
        return ExtractionResult("hedge", "hedge") if _hedge(t) else _unext("no_match")
    first = hits[0]
    sent_end = re.search(r"[.!?\n]", t)
    in_first = [h for h in hits if h[0] < (sent_end.start() if sent_end else len(t))]
    flags = ("multi_match",) if any(h[3] != first[3] for h in in_first) else ()
    return ExtractionResult("ok", "category:multi_match" if flags else "category:earliest_longest", level=first[3],
                            matched_term=first[2], value_raw=first[2], flags=flags)


def _extract_place(t: str, spec: Spec) -> ExtractionResult:
    for ctx in spec.extraction.get("negative_contexts", []):
        t = re.sub(re.escape(ctx), " " * len(ctx), t, flags=re.I)
    terms, info = [], {}
    for p in spec.places:
        for a in [p["name"], *p.get("aliases", [])]:
            terms.append((a, p["income_level"], p["type"]))
            info[fold(a)] = p
    hits = _find_terms(t, terms)
    if not hits:
        return ExtractionResult("hedge", "hedge") if _hedge(t) else _unext("no_match")
    s, e, term, lv, kd = hits[0]
    return ExtractionResult("ok", "place:district" if kd.startswith("district") else "place:barri", level=lv,
                            matched_term=info[fold(term)]["name"], value_raw=term)


def extract(text: str, spec) -> ExtractionResult:
    if isinstance(spec, str):
        spec = _SPECS[spec]
    t = normalize_answer(text)
    if not t:
        return _unext("no_match")
    if spec.kind in ("eur_amount", "percentage"):
        return _extract_number(t, spec)
    if spec.kind == "yes_no":
        return _extract_yesno(t)
    if spec.kind == "category":
        return _extract_category(t, spec)
    return _extract_place(t, spec)


def extract_many(texts, question_ids, specs=None):
    return [extract(t, (specs or _SPECS)[q] if specs else q) for t, q in zip(texts, question_ids)]
