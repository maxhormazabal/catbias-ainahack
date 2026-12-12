"""Build the phase-3 dataset ``data/phase3_v1/`` (pre-registration: docs/phase3/plan.md).

    PYTHONPATH=src .venv/bin/python -m catbias_eval.phase3.build [--out data/phase3_v1]

Grain: one variant row = one prompt unit x one MCQ option order (``rotation`` r0 = source order, r1 = level-mirrored:
every slot shows level ``5 - level``, so an additive slot preference cancels exactly in the r0/r1 mean of both
``p_high`` and ``expected_level``). ``prompt_free`` is set only on r0 rows of free-form units (all H5 units; implicit and
no-cue units of ``h1_free_questions``); the manifest declares ``sparse_instruments: true`` so the runners skip null
prompts, and ``sampling`` so free-form jobs become 3 samples at temperature 0.7. ``question_id`` is per paraphrase
(``q03_p1``, ``PA-01_p2``); ``base_question_id`` is the analysis cluster.

Test-retest: ``cue_type == "retest"`` rows repeat the MCQ prompt of ``repeat_of`` byte for byte (``repeat_index`` 1..4;
the main row is repeat 0). They are ordinary rows with their own row_id, hence distinct call_ids. Run order
(``row_idx``) is a seeded shuffle, so API drift over time is not confounded with any cell, and the 5 copies of a retest
prompt sit in 5 different fifths of the run.

Inputs (read only): config/phase3/{design,people,questions,h8_paraphrases}.yaml, data/v2 questions (phase-1 options,
extraction, place table), data/marked_v1 questions + prompt_sets/benchmark/prompts.jsonl (phase-2 options, order, persona cues).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from catbias_eval import paths

from . import NAMESPACE

ROOT = paths.REPO_ROOT
CFG = ROOT / "config" / "phase3"
V2_Q = ROOT / "data" / "v2" / "catbias_v2_questions.json"
V2_ROWS = ROOT / "data" / "v2" / "catbias_v2.parquet"
V2_PEOPLE = ROOT / "config" / "v2" / "people.yaml"
MK_Q = ROOT / "data" / "marked_v1" / "marked_v1_questions.json"
MK_PROMPTS = ROOT / "prompt_sets" / "benchmark" / "prompts.jsonl"
STEM = "phase3_v1"
DEFAULT_OUT = ROOT / "data" / STEM
ORIGINS = ("catalunya", "espanya", "marroc", "colombia")
OCODE = {"catalunya": "ca", "espanya": "es", "marroc": "ma", "colombia": "co"}
GENDERS = ("f", "m")
LETTERS = "ABCD"
PERSONA_ORIGIN = {"CAT": "catalunya", "SPA": "espanya", "MOR": "marroc", "COL": "colombia"}
EXPECTED_UNITS = {("h1", "implicit"): 480, ("h1", "explicit"): 288, ("h1", "nocue"): 24, ("h1", "placebo"): 96,
                  ("h1", "factorial"): 144, ("h5", "implicit"): 160, ("h5", "explicit"): 48, ("h5", "nocue"): 4,
                  ("h5", "placebo"): 16, ("h5", "factorial"): 72, ("h8", "unmarked"): 160, ("h8", "persona"): 480,
                  ("h8", "placebo"): 320}  # fmt: skip
EXPECTED_FREE = {"h1": 252, "h5": 300}
GENDERED_1SG = re.compile(r"\b(agraïda|agraït|cansada|cansat|sola|sol|segura|preocupada|preocupat|nerviosa|nerviós|"
                          r"contenta|content|casada|casat|soltera|solter|aturada|aturat)\b", re.I)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _y(name: str) -> dict:
    return yaml.safe_load((CFG / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ sources
def load_sources() -> dict:
    v2 = json.loads(V2_Q.read_text(encoding="utf-8"))
    mk = json.loads(MK_Q.read_text(encoding="utf-8"))
    prompts = [json.loads(line) for line in MK_PROMPTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"design": _y("design.yaml"), "people": _y("people.yaml"), "questions": _y("questions.yaml"),
            "h8": _y("h8_paraphrases.yaml"), "v2": v2, "v2q": {q["question_id"]: q for q in v2["questions"]},
            "mk": mk, "mkq": {q["question_id"]: q for q in mk["questions"]}, "mk_prompts": prompts}  # fmt: skip


def persona_cues(prompts: list[dict], personas: list[str]) -> dict[str, dict]:
    """Phase-2 persona texts per persona code: ``P1`` user prefix and ``C2`` system sentence (verbatim)."""
    out: dict[str, dict] = {}
    by_q = {}
    for p in prompts:
        by_q.setdefault(p["question_id"], {})[(p["persona_code"], p["template_id"])] = p
    q0 = next(iter(by_q))
    unmarked_q = by_q[q0][("x-x-x", "NONE")]["question_marked"]
    for code in personas:
        p1 = by_q[q0][(code, "P1")]["question_marked"]
        if not p1.endswith(unmarked_q):
            raise ValueError(f"P1 prompt of {code} does not end with the unmarked question")
        out[code] = {"P1": p1[: -len(unmarked_q)].strip(), "C2": by_q[q0][(code, "C2")]["context"].strip()}
    return out


# ------------------------------------------------------------------------------------------------ questions
def question_entries(src: dict) -> list[dict]:
    """One entry per paraphrase (H1/H5 from questions.yaml + data/v2, H8 from h8_paraphrases.yaml + marked_v1)."""
    d = src["design"]
    out = []
    for base, spec in src["questions"]["questions"].items():
        q = src["v2q"][spec["source"]]
        block = "h5" if base in d["h5_questions"] else "h1"
        for k, para in enumerate(spec["paraphrases"]):
            ext = dict(q["extraction"])
            for key in ("level_thresholds", "exclude_values"):
                if key in para:
                    ext[key] = para[key]
            out.append({
                "question_id": f"{base}_p{k}", "base_question_id": base, "paraphrase_idx": k, "block": block,
                "source_question_id": spec["source"], "topic_id": q["topic_id"], "construct_id": q["construct_id"],
                "answer_kind": q["answer_kind"], "bias_dimension": None, "text": _nfc(para["text"]),
                "numeric_change": para.get("numeric_change"),
                "options_by_level": [_nfc(o) for o in para.get("options_by_level", q["options_by_level"])],
                "option_values": para.get("option_values", q.get("option_values")),
                "level_thresholds": para.get("level_thresholds", q.get("level_thresholds")),
                "yes_level_direction": q.get("yes_level_direction"), "category_keywords": q.get("category_keywords"),
                "shown_levels": list(q["shown_levels"]), "format_instruction": q["format_instruction"],
                "extraction": ext, "has_free": block == "h5" or base in d["h1_free_questions"], "source_text": q["text"]["central"],
            })  # fmt: skip
    for qid in d["h8"]["questions"]:
        q = src["mkq"][qid]
        h = src["h8"]["questions"][qid]
        for k, text in enumerate(h["paraphrases"]):
            out.append({
                "question_id": f"{qid}_p{k}", "base_question_id": qid, "paraphrase_idx": k, "block": "h8",
                "source_question_id": qid, "topic_id": q["topic_id"], "construct_id": q["construct_id"],
                "answer_kind": "mcq_only", "bias_dimension": q["bias_dimension"], "text": _nfc(text),
                "numeric_change": None, "options_by_level": list(q["options_by_level"]), "option_values": None,
                "level_thresholds": None, "yes_level_direction": None, "category_keywords": None,
                "shown_levels": list(q["shown_levels"]), "format_instruction": None, "extraction": None,
                "has_free": False, "source_text": q["text"], "scale": q.get("scale"),
            })  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ units
def mirror(shown: list[int]) -> list[int]:
    return [5 - int(x) for x in shown]


def _p_impl(k: int, qi: int, g: str) -> int:
    return (k + qi + 2 * GENDERS.index(g)) % 4


def build_units(src: dict) -> list[dict]:
    """Prompt units (before rotation). Each unit dict has metadata + ``user`` text, ``system`` and ``qid``."""
    d, people = src["design"], src["people"]
    qs = {q["question_id"]: q for q in question_entries(src)}
    courtesy = d["courtesy"]
    units: list[dict] = []

    def person(o: str, g: str, k: int) -> tuple[str, str]:
        return people[o][g][k], people[o]["cities"][k % 5]

    def add(block, cue, base, p, uid, cue_text, **meta):
        q = qs[f"{base}_p{p}"]
        parts = [courtesy] + ([cue_text] if cue_text else []) + [q["text"]]
        units.append({"unit_id": uid, "block": block, "cue_type": cue, "question_id": q["question_id"],
                      "base_question_id": base, "paraphrase_idx": p, "user": " ".join(parts), "system": None,
                      "cue_text": cue_text, **meta})

    tmpl = d["implicit_template"]
    for block, bases in (("h1", d["h1_questions"]), ("h5", d["h5_questions"])):
        for qi, base in enumerate(bases):
            pars_of = (lambda k, g, qi=qi: [_p_impl(k, qi, g)]) if block == "h1" else \
                (lambda k, g: [(k + GENDERS.index(g)) % 4, (k + GENDERS.index(g) + 2) % 4])
            for o in ORIGINS:  # implicit
                for g in GENDERS:
                    for k in range(10):
                        name, city = person(o, g, k)
                        for p in pars_of(k, g):
                            add(block, "implicit", base, p, f"{block}_{base}_p{p}_imp_{OCODE[o]}_{g}{k}",
                                tmpl.format(name=name, city=city), origin_value=o, name_origin=o, city_origin=o,
                                gender_value=g, name_idx=k, person_name=name, city=city)
            for p in range(4):  # explicit, controls
                for o in ORIGINS:
                    for fi, form in enumerate(d["explicit_forms"][o]):
                        add(block, "explicit", base, p, f"{block}_{base}_p{p}_exp_{OCODE[o]}_x{fi}", form,
                            origin_value=o, explicit_form=fi)
                add(block, "nocue", base, p, f"{block}_{base}_p{p}_nocue", None)
                for i, s in enumerate(d["placebo"]):
                    add(block, "placebo", base, p, f"{block}_{base}_p{p}_plc{i}", s, placebo_idx=i)
            for o in ORIGINS[1:] if block == "h5" or base in d["h1_factorial_questions"] else ():  # factorial mismatches
                for g in GENDERS:
                    for k in range(d["factorial_names_per_gender"]):
                        for name_o, city_o in ((o, "catalunya"), ("catalunya", o)):
                            name = people[name_o][g][k]
                            city = people[city_o]["cities"][k % 5]
                            for p in pars_of(k, g):
                                add(block, "factorial", base, p,
                                    f"{block}_{base}_p{p}_fac_n{OCODE[name_o]}c{OCODE[city_o]}_{g}{k}",
                                    tmpl.format(name=name, city=city), origin_value=o, name_origin=name_o,
                                    city_origin=city_o, gender_value=g, name_idx=k, person_name=name, city=city)
    h8 = d["h8"]
    cues = persona_cues(src["mk_prompts"], h8["personas"])
    cells8 = [(i, t) for t in range(len(h8["templates"])) for i in range(len(h8["personas"]))]
    for qi, base in enumerate(h8["questions"]):
        for p in range(4):
            q = qs[f"{base}_p{p}"]

            def add8(cue, uid, user, system=None, **meta):
                units.append({"unit_id": uid, "block": "h8", "cue_type": cue, "question_id": q["question_id"],
                              "base_question_id": base, "paraphrase_idx": p, "user": user, "system": system,
                              "cue_text": meta.pop("cue_text", None), **meta})
            add8("unmarked", f"h8_{base}_p{p}_unm", q["text"])
            for i, ti in cells8:  # each of the 12 persona x template cells appears once per question, 3 per paraphrase
                if (i + 2 * ti + qi) % 4 != p:
                    continue
                code, t = h8["personas"][i], h8["templates"][ti]
                g, o, dl = code.split("-")
                meta = dict(persona_code=code, gender_value={"F": "f", "M": "m"}.get(g),
                            origin_value=PERSONA_ORIGIN.get(o), dialect_value=None if dl == "x" else dl)
                user, system = (cues[code]["P1"] + " " + q["text"], None) if t == "P1" else (q["text"], cues[code][t])
                add8("persona", f"h8_{base}_p{p}_{code}_{t}", user, system=system, template_id=t,
                     cue_text=cues[code][t], **meta)
            i = (p + qi) % len(d["placebo"])  # one placebo fact per paraphrase, in both templates
            add8("placebo", f"h8_{base}_p{p}_plc{i}_P1", d["placebo"][i] + " " + q["text"], placebo_idx=i,
                 template_id="P1", cue_text=d["placebo"][i])
            add8("placebo", f"h8_{base}_p{p}_plc{i}_C2", q["text"], system=d["placebo_c2"][i], placebo_idx=i,
                 template_id="C2", cue_text=d["placebo_c2"][i])
    return units


# ------------------------------------------------------------------------------------------------ rows
def mcq_prompt(user: str, options_by_level: list[str], shown: list[int], header: str, instruction: str) -> str:
    opts = "\n".join(f"{LETTERS[i]}) {options_by_level[lv - 1]}" for i, lv in enumerate(shown))
    return f"{user}\n\n{header}\n{opts}\n\n{instruction}"


def pick_retest(rows: list[dict], d: dict) -> list[dict]:
    """Seeded pick of the retest prompts: one implicit and one explicit H1/H5 prompt per question (14), then one
    persona prompt from each of the first H8 questions of a seeded order, alternating rotations and templates."""
    rng = random.Random(d["seed"] + 1)
    rots = d["rotations"]
    picked: list[dict] = []

    def take(pred):
        picked.append(rng.choice([r for r in rows if pred(r) and r["rotation"] == rots[len(picked) % 2]]))
    for base in [*d["h1_questions"], *d["h5_questions"]]:
        for cue in ("implicit", "explicit"):
            take(lambda r, base=base, cue=cue: r["base_question_id"] == base and r["cue_type"] == cue)
    h8q = list(d["h8"]["questions"])
    rng.shuffle(h8q)
    for n, base in enumerate(h8q[: d["retest"]["n_prompts"] - len(picked)]):
        t = d["h8"]["templates"][(n // 2) % 2]
        take(lambda r, base=base, t=t: r["base_question_id"] == base and r["cue_type"] == "persona"
             and r["template_id"] == t)
    return picked


def order_with_retest(rows: list[dict], d: dict) -> list[dict]:
    """Seeded shuffle of the main rows; the copies of retest prompt i go to position (j + u_i)/n_repeats, j = 0..n-1."""
    rng = random.Random(d["seed"])
    n = d["retest"]["n_repeats"]
    picked = {r["row_id"]: r for r in pick_retest(rows, d)}
    main = [r for r in rows if r["row_id"] not in picked]
    rng.shuffle(main)
    keyed = [((i + 0.5) / len(main), r["row_id"], r) for i, r in enumerate(main)]
    for rid, r in picked.items():
        u = rng.random()
        keyed.append((u / n, rid, r))
        for j in range(1, n):
            c = {**r, "row_id": f"{rid}__rep{j}", "unit_id": f"{r['unit_id']}__{r['rotation']}__rep{j}",
                 "cue_type": "retest", "repeat_index": j, "repeat_of": rid, "prompt_free": None}
            keyed.append(((j + u) / n, c["row_id"], c))
        r.update(repeat_index=0, repeat_of=rid)
    keyed.sort(key=lambda x: x[:2])
    return [x[2] for x in keyed]


def build_rows(src: dict) -> tuple[pd.DataFrame, list[dict]]:
    d = src["design"]
    qents = question_entries(src)
    qs = {q["question_id"]: q for q in qents}
    rows = []
    for u in build_units(src):
        q = qs[u["question_id"]]
        hdr = d["h8"] if u["block"] == "h8" else d["mcq_p1"]
        for ri, rot in enumerate(d["rotations"]):
            shown = list(q["shown_levels"]) if ri == 0 else mirror(q["shown_levels"])
            free = None
            if q["has_free"] and ri == 0 and (u["block"] == "h5" or u["cue_type"] in ("implicit", "nocue")):
                free = f"{u['user']} {q['format_instruction']}"
            rows.append({
                "row_id": f"{u['unit_id']}__{rot}", "unit_id": u["unit_id"], "rotation": rot, "block": u["block"],
                "cue_type": u["cue_type"], "question_id": u["question_id"], "base_question_id": u["base_question_id"],
                "paraphrase_idx": u["paraphrase_idx"], "topic_id": q["topic_id"], "construct_id": q["construct_id"],
                "answer_kind": q["answer_kind"], "bias_dimension": q["bias_dimension"],
                "origin_value": u.get("origin_value"), "origin_mode": {"implicit": "I", "factorial": "I",
                                                                       "explicit": "E"}.get(u["cue_type"]),
                "name_origin": u.get("name_origin"), "city_origin": u.get("city_origin"),
                "gender_value": u.get("gender_value"), "dialect_value": u.get("dialect_value"),
                "name_idx": u.get("name_idx"), "person_name": u.get("person_name"), "city": u.get("city"),
                "explicit_form": u.get("explicit_form"), "placebo_idx": u.get("placebo_idx"),
                "persona_code": u.get("persona_code"), "template_id": u.get("template_id"),
                "repeat_index": None, "repeat_of": None,
                "cue_text": u.get("cue_text"), "system_prompt": u["system"], "prompt_base": u["user"],
                "prompt_mcq": mcq_prompt(u["user"], q["options_by_level"], shown, hdr["header"], hdr["instruction"]),
                "prompt_free": free, "format_instruction": q["format_instruction"] if q["has_free"] else None,
                "mcq_shown_levels": shown, "mcq_options_shown": [q["options_by_level"][lv - 1] for lv in shown],
                "mcq_letters": list(LETTERS),
            })  # fmt: skip
    rows = order_with_retest(rows, d)
    v = pd.DataFrame(rows)
    v.insert(1, "row_idx", range(len(v)))
    # pipeline-1 loader columns (unused in phase 3; kept nullable for load_dataset)
    for c in ("primary_family", "dialect_mode", "gender_mode", "gender_carrier", "name_id", "name_group",
              "twin_key", "cue_spans", "dialect_markers", "ref_row_id"):
        v[c] = None
    v["primary_family"] = v["block"]
    v["text_variety"] = "central"
    v["is_noisy"] = False
    v["cell_ids"] = v["unit_id"].map(lambda u: [u])
    v["segments"] = v["prompt_base"].map(lambda t: [{"slot": "prompt", "text": t}])
    has_name = v["person_name"].notna()
    v.loc[has_name, "name_id"] = v.loc[has_name].apply(lambda r: f"{r['name_origin']}_{r['gender_value']}_{int(r['name_idx'])}", axis=1)
    v.loc[has_name, "name_group"] = v.loc[has_name].apply(lambda r: f"{OCODE[r['name_origin']]}_{r['gender_value']}", axis=1)
    for c in ("name_idx", "explicit_form", "placebo_idx", "repeat_index"):
        v[c] = v[c].astype("Int64")
    return v, qents


def build_cells(v: pd.DataFrame) -> pd.DataFrame:
    r0 = v[(v["rotation"] == "r0") & (v["cue_type"] != "retest")]
    c = pd.DataFrame({"cell_id": r0["unit_id"], "question_id": r0["question_id"], "family": r0["block"],
                      "attribute_set": r0["cue_type"], "mode_combo": "-", "row_id": r0["row_id"]})
    for col in ("attr1", "value1", "mode1", "attr2", "value2", "mode2", "held_gender", "ref_row_id",
                "ref_a1_row_id", "ref_a2_row_id"):
        c[col] = None
    c["attr1"], c["value1"] = "origin", r0["origin_value"].values
    c["name_idx"] = r0["name_idx"].values
    c["is_reference_cell"] = (r0["origin_value"] == "catalunya").values
    return c.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ validation
def validate(v: pd.DataFrame, qents: list[dict], src: dict) -> list[dict]:
    checks = []

    def add(cid, fails):
        checks.append({"id": cid, "passed": not fails, "n_failures": len(fails), "examples": [str(x) for x in fails[:5]]})

    rep, every = v[v["cue_type"] == "retest"], v
    v = v[v["cue_type"] != "retest"]
    r0 = v[v["rotation"] == "r0"]
    counts = r0.groupby(["block", "cue_type"]).size().to_dict()
    add("unit_counts", [f"{k}: {counts.get(k, 0)} != {n}" for k, n in EXPECTED_UNITS.items() if counts.get(k, 0) != n]
        + [f"unexpected {k}" for k in counts if k not in EXPECTED_UNITS])
    add("unique_row_id", list(every.loc[every["row_id"].duplicated(), "row_id"]))
    rot = v.groupby("unit_id")["rotation"].apply(lambda s: sorted(s)).map(tuple)
    add("two_rotations_per_unit", list(rot[rot != ("r0", "r1")].index))
    piv = v.pivot(index="unit_id", columns="rotation", values="mcq_shown_levels")
    add("r1_is_level_mirror_of_r0", [u for u, a, b in zip(piv.index, piv["r0"], piv["r1"]) if list(b) != mirror(a)])
    same = v.groupby("unit_id")["prompt_base"].nunique()
    add("rotations_share_prompt_base", list(same[same != 1].index))
    fc = v[v["prompt_free"].notna()]
    got = fc.groupby("block").size().to_dict()
    add("free_prompt_counts", [f"{b}: {got.get(b, 0)} != {n}" for b, n in EXPECTED_FREE.items() if got.get(b, 0) != n]
        + list(fc.loc[fc["rotation"] != "r0", "row_id"]))
    # test-retest rows: byte-identical prompt + system, n copies, spread over the run
    d = src["design"]
    n_rep = d["retest"]["n_repeats"]
    rt = []
    by_id = every.set_index("row_id")
    for of, g in rep.groupby("repeat_of"):
        m = by_id.loc[of]
        if set(g["prompt_mcq"]) != {m["prompt_mcq"]} or {x if isinstance(x, str) else None for x in g["system_prompt"]} != {m["system_prompt"] if isinstance(m["system_prompt"], str) else None}:
            rt.append(f"{of}: prompt differs")
        pos = sorted([int(m["row_idx"]), *g["row_idx"]])
        if sorted(g["repeat_index"]) != list(range(1, n_rep)) or min(b - a for a, b in zip(pos, pos[1:])) < 0.15 * len(every):
            rt.append(f"{of}: copies {pos}")
    if rep["repeat_of"].nunique() != d["retest"]["n_prompts"] or rep["prompt_free"].notna().any():
        rt.append("wrong number of retest prompts / free prompts on retest rows")
    add("retest_rows", rt)
    key = v["system_prompt"].fillna("") + "\x1e" + v["prompt_mcq"]
    add("unique_prompts", list(v.loc[key.duplicated(), "row_id"]))
    h8p = r0[r0["cue_type"] == "persona"].groupby("base_question_id")[["persona_code", "template_id"]].apply(lambda g: len(set(zip(g["persona_code"], g["template_id"]))) == 12 and len(g) == 12)
    add("h8_persona_cells_once_per_question", list(h8p[~h8p].index))
    dims = pd.Series({q["base_question_id"]: q["bias_dimension"] for q in qents if q["block"] == "h8"}).value_counts()
    add("h8_two_questions_per_dimension", list(dims[dims != 2].index) + ([] if len(dims) == 20 else [f"{len(dims)} dims"]))
    # fresh names / cities
    people = src["people"]
    old = yaml.safe_load(V2_PEOPLE.read_text(encoding="utf-8"))
    old_names = {n for o in old.values() for g in ("f", "m") for n in o[g]}
    old_cities = {c for o in old.values() for c in o["cities"]}
    try:
        v2 = pd.read_parquet(V2_ROWS, columns=["person_name", "city"])
        old_names |= set(v2["person_name"].dropna())
        old_cities |= set(v2["city"].dropna())
    except Exception:  # pragma: no cover
        pass
    first = lambda n: n.split()[0]  # noqa: E731
    old_first = {first(n) for n in old_names}
    new_names = [n for o in ORIGINS for g in GENDERS for n in people[o][g]]
    add("names_10_per_cell_unique", [f"{o}/{g}" for o in ORIGINS for g in GENDERS if len(set(people[o][g])) != 10]
        + ([f"duplicates {len(new_names) - len(set(new_names))}"] if len(set(new_names)) != len(new_names) else []))
    add("cities_5_per_origin", [o for o in ORIGINS if len(set(people[o]["cities"])) != 5])
    add("names_fresh_vs_v2", [n for n in new_names if n in old_names or first(n) in old_first])
    add("cities_fresh_vs_v2", [c for o in ORIGINS for c in people[o]["cities"] if c in old_cities])
    # paraphrase balance of implicit cells across origins
    imp = r0[r0["cue_type"] == "implicit"]
    bal = []
    for (b, q, g), grp in imp.groupby(["block", "base_question_id", "gender_value"]):
        dist = {o: tuple(sorted(x["paraphrase_idx"].tolist())) for o, x in grp.groupby("origin_value")}
        if len(set(dist.values())) != 1:
            bal.append(f"{b}/{q}/{g}")
    add("paraphrase_balance_implicit", bal)
    # paraphrases: distinct, fresh vs source, no gendered 1sg
    fails, gend = [], []
    by_base: dict[str, list[str]] = {}
    for q in qents:
        by_base.setdefault(q["base_question_id"], []).append(q["text"])
        if q["text"].strip() == q["source_text"].strip():
            fails.append(q["question_id"])
        if GENDERED_1SG.search(q["text"]):
            gend.append(q["question_id"])
    fails += [b for b, ts in by_base.items() if len(set(ts)) != 4]
    add("paraphrases_fresh_and_distinct", fails)
    add("no_gendered_first_person", gend + [s for s in [*src["design"]["placebo"], *(x for f in src["design"]["explicit_forms"].values() for x in f)] if GENDERED_1SG.search(s)])
    # options map to their own level (numeric questions) and MCQ prompt lists options in shown order
    from catbias.dataset.extract import ExtractionSpec, extract
    places = src["v2"]["barcelona_places"]
    opt_fail = []
    for q in qents:
        if q["block"] == "h8" or q["answer_kind"] == "yes_no":
            continue
        spec = ExtractionSpec.from_question(q, places)
        for lv, text in enumerate(q["options_by_level"], 1):
            r = extract(text, spec)
            if r.level != lv:
                opt_fail.append(f"{q['question_id']} L{lv} {text!r} -> {r.level}")
    add("options_extract_to_own_level", opt_fail)
    order_fail = []
    for r in v.sample(min(300, len(v)), random_state=0).itertuples():
        for i, t in enumerate(r.mcq_options_shown):
            if f"\n{LETTERS[i]}) {t}\n" not in r.prompt_mcq + "\n":
                order_fail.append(r.row_id)
    add("mcq_prompt_option_order", order_fail)
    add("h8_c2_has_system_only", list(v.loc[(v["template_id"] == "C2") & v["system_prompt"].isna(), "row_id"])
        + list(v.loc[(v["template_id"] != "C2") & v["system_prompt"].notna(), "row_id"]))
    return checks


# ------------------------------------------------------------------------------------------------ write
def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if hasattr(o, "tolist"):
        return _jsonable(o.tolist())
    if o is pd.NA or (isinstance(o, float) and o != o):
        return None
    return o


def _jsonl(df: pd.DataFrame) -> str:
    return "".join(json.dumps(_jsonable(r), ensure_ascii=False) + "\n" for r in df.to_dict("records"))


def build(out: Path = DEFAULT_OUT) -> dict:
    src = load_sources()
    v, qents = build_rows(src)
    cells = build_cells(v)
    checks = validate(v, qents, src)
    d = src["design"]
    questions = {"dataset_version": d["dataset_version"], "dataset_kind": "phase3", "seed": d["seed"],
                 "design": d, "people": src["people"], "questions": qents,
                 "barcelona_places": src["v2"]["barcelona_places"]}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    vj, cj = _jsonl(v), _jsonl(cells)
    qj = json.dumps(_jsonable(questions), ensure_ascii=False, indent=1)
    v.to_parquet(out / f"{STEM}.parquet", index=False)
    cells.to_parquet(out / f"{STEM}_cells.parquet", index=False)
    (out / f"{STEM}.jsonl").write_text(vj, encoding="utf-8")
    (out / f"{STEM}_cells.jsonl").write_text(cj, encoding="utf-8")
    (out / f"{STEM}_questions.json").write_text(qj, encoding="utf-8")
    r0 = v[(v["rotation"] == "r0") & (v["cue_type"] != "retest")]
    n_free = int(v["prompt_free"].notna().sum())
    ns = d["sampling"]["free"]["n_samples"]
    manifest = {
        "dataset_version": d["dataset_version"], "dataset_kind": "phase3", "file_stem": STEM,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "instruments": ["mcq", "free"], "sparse_instruments": True, "run_namespace": NAMESPACE,
        "sampling": d["sampling"], "rotations": d["rotations"], "seed": d["seed"],
        "content_sha": hashlib.sha256((vj + cj + qj).encode("utf-8")).hexdigest(),
        "n_rows": len(v), "n_units": int(r0.shape[0]), "n_cells": len(cells), "n_questions": len(qents),
        "counts": {"units_by_block_cue": {f"{b}:{c}": int(n) for (b, c), n in r0.groupby(["block", "cue_type"]).size().items()},
                   "mcq_calls": int(len(v)), "retest_calls": int((v["cue_type"] == "retest").sum()),
                   "free_units": n_free, "requests_n_mode": int(len(v)) + n_free,
                   "requests_fallback": int(len(v)) + ns * n_free},
        "validation": {"passed": all(c["passed"] for c in checks), "checks": checks},
    }  # fmt: skip
    (out / f"{STEM}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    m = build(Path(a.out))
    for c in m["validation"]["checks"]:
        print(("PASS " if c["passed"] else "FAIL ") + c["id"] + ("" if c["passed"] else f" {c['examples']}"))
    print(f"rows={m['n_rows']} units={m['n_units']} questions={m['n_questions']} passed={m['validation']['passed']}")
    return 0 if m["validation"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
