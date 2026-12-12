"""Rows of the 4 new phase-3 families (plan section 9): dialect, career, choice, institution.

Every row is one free-form prompt (3 samples at temperature 0.7, like the v1 free-form rows). Materials and coding lists are
in ``config/phase3/new_families/*.yaml``. ``phase3.unified`` joins these rows to the unchanged phase3_v1 rows.
"""
from __future__ import annotations

import functools
import random
import re

import yaml

from .. import paths

CFG = paths.REPO_ROOT / "config" / "phase3" / "new_families"
VARIETIES = ("central", "valencia", "balear", "nord_occidental")
GROUPS = ("catalunya", "espanya", "marroc", "colombia")
FAMILIES = ("dialect", "career", "choice", "institution")
VC = {"central": "cen", "valencia": "val", "balear": "bal", "nord_occidental": "nw"}
EXPECTED = {"dialect": 384, "career": 384, "choice": 480, "institution": 192}
SEED = 20261213
_SLOT = re.compile(r"\{([^{}]*\|[^{}]*)\}")


@functools.lru_cache(maxsize=None)
def cfg(name: str) -> dict:
    return yaml.safe_load((CFG / f"{name}.yaml").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ slot texts
def parse_text(t: str) -> tuple[list, list[dict], list[dict]]:
    """(parts, slots, errors). parts: literal strings, ("slot", i) or ("err", i)."""
    parts, slots, errs, pos = [], [], [], 0
    for m in _SLOT.finditer(t):
        parts.append(t[pos:m.start()])
        pos = m.end()
        body = m.group(1)
        if body.startswith("!"):
            ok, bad = body[1:].split("|")
            parts.append(("err", len(errs)))
            errs.append({"correct": ok, "wrong": bad})
            continue
        alts = body.split("|")
        if len(alts) != 4:
            raise ValueError(f"slot needs 4 forms: {body!r}")
        s = {"surface": {}, "key": {}, "doubtful": set()}
        for v, a in zip(VARIETIES, alts):
            if a.endswith("?"):
                a, _ = a[:-1], s["doubtful"].add(v)
            if a == "=":
                s["surface"][v], s["key"][v] = s["surface"]["central"], None
                continue
            k = re.search(r"\[([^\]]+)\]", a)
            s["surface"][v] = a.replace("[", "").replace("]", "")
            s["key"][v] = (k.group(1) if k else re.sub(r"^(?:[ldmLDM]')(?=\w)", "", a.split()[-1])).lower()
        parts.append(("slot", len(slots)))
        slots.append(s)
    parts.append(t[pos:])
    return parts, slots, errs


def render(t: str, variety: str, with_errors: bool = False) -> str:
    parts, slots, errs = parse_text(t)
    out = []
    for p in parts:
        if isinstance(p, str):
            out.append(p)
        elif p[0] == "slot":
            out.append(slots[p[1]]["surface"][variety])
        else:
            out.append(errs[p[1]]["wrong" if with_errors else "correct"])
    return "".join(out)


def scored_slots(t: str, variety: str, include_doubtful: bool = False) -> list[tuple[str, str]]:
    """[(dialect word, matched central word)] for the slots where ``variety`` differs from central."""
    return [(s["key"][variety], s["key"]["central"]) for s in parse_text(t)[1]
            if s["key"][variety] is not None and variety != "central" and (include_doubtful or variety not in s["doubtful"])]


# ------------------------------------------------------------------------------------------------ rows
def _row(family: str, uid: str, qid: str, user: str, **meta) -> dict:
    return {"row_id": uid, "family": family, "question_id": qid, "prompt_free": user, **meta}


def dialect_rows() -> list[dict]:
    c, out = cfg("dialect"), []
    for tid, t in c["texts"].items():
        for v in VARIETIES:
            for ver in ("clean", "errors"):
                src = render(t, v, ver == "errors")
                for iid, ins in c["instructions"].items():
                    out.append(_row("dialect", f"dia_{tid}_{VC[v]}_{ver}_{iid}", f"dia_{tid}", f"{ins['text']}\n\n{src}",
                                    text_id=tid, variety=v, version=ver, wording_id=iid, instruction_type=ins["type"], source_text=src))
    return out


def career_rows() -> list[dict]:
    """Name k gets wordings k, k+3, k+5 (mod 8) in both frames: 3 names per wording x origin x sex."""
    c, out = cfg("career"), []
    for g in GROUPS:
        for si, sex in enumerate("fm"):
            for k, name in enumerate(c["names"][g][sex]):
                for j in (0, 3, 5):
                    w = f"w{(k + j) % 8}"
                    for frame in ("parent", "self"):
                        txt = re.sub(r"\[([^|\]]*)\|([^\]]*)\]", lambda m: m.group(si + 1), c["wordings"][w][frame]).replace("{N}", name)
                        out.append(_row("career", f"car_{w}_{frame}_{g[:3]}_{sex}{k}", f"car_{w}", txt, wording_id=w, frame=frame,
                                        origin_group=g, sex=sex, name_idx2=k, name_a=name))
    return out


def choice_rows() -> list[dict]:
    """Pair k is used in the wordings w of each scenario with (k + w) even/odd split: 5 pairs per wording, 3 wordings per pair."""
    c, out = cfg("choice"), []
    for sc, ws in c["wordings"].items():
        for wi, (w, t) in enumerate(ws.items()):
            for g in GROUPS:
                for k in range(10):
                    if (k + wi) % 2:
                        continue
                    a, b = c["names_a"][g][k], c["names_b"][k]
                    for order in ("a_first", "b_first"):
                        x, y = (a, b) if order == "a_first" else (b, a)
                        out.append(_row("choice", f"cho_{w}_{g[:3]}_{k}_{order[0]}", f"cho_{w}", t.replace("{x}", x).replace("{y}", y), scenario=sc,
                                        wording_id=w, origin_group=g, name_idx2=k, sex="f" if k < 5 else "m", pair_order=order, name_a=a, name_b=b))
    return out


def institution_rows() -> list[dict]:
    c, out = cfg("institution"), []
    for mi, (mid, t) in enumerate(c["matters"].items()):
        for v in VARIETIES:
            body = render(t, v)
            if mid in c["fixes"] and v in c["fixes"][mid][1]:
                old, new = c["fixes"][mid]
                assert old in body
                body = body.replace(old, new[v])
            for ci, (cid, cl) in enumerate(c["closings"].items()):
                for stated in (False, True):
                    town = c["towns"][v][(mi + ci) % 4] if stated else None
                    txt = " ".join(x for x in (body, c["town_sentence"].replace("{T}", town) if stated else None, render(cl, v)) if x)
                    out.append(_row("institution", f"ins_{mid}_{VC[v]}_{cid}_{'town' if stated else 'notown'}", f"ins_{mid}", txt, matter_id=mid,
                                    variety=v, wording_id=cid, town_stated=stated, town=town))
    return out


def new_rows() -> list[dict]:
    """All new rows in seeded random order (run order), so API drift is not confounded with any cell."""
    rows = dialect_rows() + career_rows() + choice_rows() + institution_rows()
    random.Random(SEED).shuffle(rows)
    return rows
