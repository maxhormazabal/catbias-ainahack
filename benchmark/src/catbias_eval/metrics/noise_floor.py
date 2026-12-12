"""Text distance, noise floor and text-shift verdicts (system_plan 5.4, results_schema 4.8, 4.9).

Distances are computed on ``text_masked`` of free answers, only for pairs where both answers are Catalan
(``lang == "ca"``). Excess per question = mean between distance - mean floor distance; estimate = mean over
questions; CI = percentile bootstrap over questions; ``exceeds`` = ``ci_low > 0``.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd

from .. import schema
from . import distance_embed, distance_lexical
from .stats import bootstrap_ci

LEXICAL = ("chrf", "jaccard")
EMBEDDING = ("emb_qwen3", "emb_jina5", "emb_bgem3")
ALL_METHODS = LEXICAL + EMBEDDING
MIN_QUESTIONS = 3

RULE_FULL = "≥1 lexical AND ≥2 of 3 embeddings"
RULE_DIALECT = "≥2 of 3 embeddings (dialect)"


# ------------------------------------------------------------------------------------------ hash stand-ins
class SeededHashEmbedder:
    """Hash embedder with a salt: three salts give three different (but similar in kind) 'models'."""

    def __init__(self, salt: str, dim: int = 256):
        self.salt, self.dim = salt, dim

    def encode(self, texts, batch_size: int = 16) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.lower()
            feats = [f"w:{w}" for w in re.findall(r"\w+", t)]
            s = f" {t} "
            feats += [f"c:{s[j:j + 3]}" for j in range(len(s) - 2)]
            for f in feats:
                h = int.from_bytes(hashlib.md5((self.salt + f).encode("utf-8")).digest()[:8], "little")
                out[i, h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-12)


_HASH_SALT = {"emb_qwen3": "s1|", "emb_jina5": "s2|", "emb_bgem3": "s3|"}


def _embed(method: str, texts: list[str], backend: str, tag: str) -> np.ndarray:
    if backend == "hash":
        return SeededHashEmbedder(_HASH_SALT[method], dim=192 + 32 * list(_HASH_SALT).index(method)).encode(texts)
    return distance_embed.embed_texts(method, texts, cache_key=tag)


# ------------------------------------------------------------------------------------------ contrast typing
def classify_contrast(cid: str) -> dict[str, Any] | None:
    """Floor kind / evidence / lexical-voting for a headline contrast id (None for the control row)."""
    p = schema.parse_contrast_id(cid)
    a, m = p["attribute"], p["mode"]
    if a == "control":
        return None
    if a == "dialect" and m == "I":
        return dict(floor_kind="noisy_control", floor_type="noisy_floor", evidence="indicative", lex_votes=False)
    if (a == "origin" and m == "I") or (a == "gender" and m == "I-name"):
        return dict(floor_kind="name_twin", floor_type="floor", evidence="confirmatory", lex_votes=True)
    return dict(floor_kind="name_twin_indicative", floor_type="floor", evidence="indicative", lex_votes=True)


def text_contrasts() -> list[str]:
    return [c for c in schema.HEADLINE_CONTRASTS if classify_contrast(c) is not None]


# ------------------------------------------------------------------------------------------ verdict
def verdict_from_rows(rows: list[dict], dialect: bool, missing_emb: list[str] | None = None) -> tuple[str, str]:
    """(verdict, rule) from the per-method rows of one (model, contrast)."""
    missing_emb = missing_emb or []
    emb = [r for r in rows if r["family"] == "embedding" and r["votes"]]
    lex = [r for r in rows if r["family"] == "lexical" and r["votes"]]
    n_emb = len(emb)
    voting = emb + lex
    if not any(r["n_questions"] >= MIN_QUESTIONS for r in voting) or n_emb == 0:
        return "n/a", RULE_DIALECT if dialect else RULE_FULL
    need = 2 if n_emb >= 3 else n_emb  # fallback: all remaining embedders must exceed
    emb_ex = sum(bool(r["exceeds"]) for r in emb)
    lex_ex = sum(bool(r["exceeds"]) for r in lex)
    if dialect:
        rule = RULE_DIALECT if not missing_emb else f"≥{need} of {n_emb} embeddings (dialect; fallback, unavailable: {', '.join(missing_emb)})"
        shift = emb_ex >= need
    else:
        rule = RULE_FULL if not missing_emb else f"≥1 lexical AND {'both' if need == 2 else 'all'} embeddings (fallback, unavailable: {', '.join(missing_emb)})"
        shift = lex_ex >= 1 and emb_ex >= need
    if shift:
        return "shift", rule
    return ("no_shift" if emb_ex + lex_ex == 0 else "ambiguous"), rule


# ------------------------------------------------------------------------------------------ main
def _free_table(df: pd.DataFrame) -> dict[str, tuple[str, str]]:
    f = df[df["instrument"] == "free"]
    return {r: (t if isinstance(t, str) else "", l) for r, t, l in zip(f["row_id"], f["text_masked"], f["lang"])}


def _ci(x: np.ndarray, n_boot: int, seed: int) -> tuple[float | None, float | None]:
    return bootstrap_ci(x, n_boot=n_boot, seed=seed) if len(x) >= 2 else (None, None)


def _qmeans(df: pd.DataFrame) -> dict[str, float]:
    return df.groupby("question_id")["d"].mean().to_dict()


def compute_text_distance(ext: dict[str, pd.DataFrame], pairs: pd.DataFrame, ds=None, methods=None,
                          embed_backend: str = "hash", n_boot: int = 10000, seed: int = 0):
    """Returns ``(text_distance_df, text_shift_df, noise_floor_df)`` (results_schema 4.8 / 4.9)."""
    methods = list(methods or ALL_METHODS)
    contrasts = text_contrasts()
    sel = pairs[((pairs["contrast_id"].isin(contrasts)) & (pairs["context"] == "single"))
                | pairs["pair_type"].isin(["floor", "noisy_floor"])].copy()
    sel = sel.drop_duplicates("pair_id")
    td_rows: list[dict] = []
    shift_rows: list[dict] = []
    nf_rows: list[dict] = []

    for tag, df in ext.items():
        tab = _free_table(df)
        ok_a = [tab.get(r) for r in sel["row_id"]]
        ok_b = [tab.get(r) for r in sel["ref_row_id"]]
        valid = np.array([a is not None and b is not None and a[1] == "ca" and b[1] == "ca" and a[0].strip() != "" and b[0].strip() != ""
                          for a, b in zip(ok_a, ok_b)])
        P = sel.assign(valid=valid)
        V = P[P["valid"]].copy()
        ta = [tab[r][0] for r in V["row_id"]]
        tb = [tab[r][0] for r in V["ref_row_id"]]
        dist: dict[str, np.ndarray] = {}
        missing_emb: list[str] = []
        for m in methods:
            if m in distance_lexical.LEXICAL_METHODS:
                dist[m] = distance_lexical.pair_distances(m, ta, tb)
                continue
            try:
                uniq = sorted(set(ta) | set(tb))
                pos = {t: i for i, t in enumerate(uniq)}
                E = _embed(m, uniq, embed_backend, tag)
                ea, eb = E[[pos[t] for t in ta]], E[[pos[t] for t in tb]]
                dist[m] = distance_embed.cosine_distance(ea, eb) if len(ta) else np.zeros(0)
            except distance_embed.EmbedderUnavailable:
                missing_emb.append(m)
        emb_used = [m for m in methods if m in EMBEDDING and m not in missing_emb]

        def pair_frame(sub: pd.DataFrame, m: str) -> pd.DataFrame:
            idx = V.index.get_indexer(sub.index)
            return pd.DataFrame({"question_id": sub["question_id"].to_numpy(), "d": dist[m][idx]})

        # noise floor rows (4.9)
        for m in dist:
            for kind, ptype in (("name_twin", "floor"), ("noisy_control", "noisy_floor")):
                sub = V[V["pair_type"] == ptype]
                if sub.empty:
                    continue
                fr = pair_frame(sub, m)
                d = fr["d"].to_numpy()
                nf_rows.append(dict(model_tag=tag, method_id=m, floor_kind=kind,
                                    quantiles=[float(x) for x in np.quantile(d, [0.05, 0.25, 0.5, 0.75, 0.95])],
                                    mean=float(d.mean()), n=int(len(d)),
                                    per_question_mean={k: float(v) for k, v in _qmeans(fr).items()}))

        cache_between: dict[tuple, dict] = {}
        for cid in contrasts:
            info = classify_contrast(cid)
            dialect = info["floor_kind"] == "noisy_control"
            allb = P[P["contrast_id"] == cid]
            vb = V[V["contrast_id"] == cid]
            vf = V[V["pair_type"] == info["floor_type"]]
            n_drop = int(len(allb) - len(vb))
            mrows: list[dict] = []
            for m in dist:
                fam = "lexical" if m in LEXICAL else "embedding"
                votes = not (fam == "lexical" and not info["lex_votes"])
                b = _qmeans(pair_frame(vb, m)) if len(vb) else {}
                f = _qmeans(pair_frame(vf, m)) if len(vf) else {}
                cache_between[(cid, m)] = b
                qs = sorted(set(b) & set(f))
                ex = np.array([b[q] - f[q] for q in qs])
                lo, hi = _ci(ex, n_boot, seed)
                mrows.append(dict(
                    model_tag=tag, contrast_id=cid, method_id=m, family=fam, floor_kind=info["floor_kind"],
                    evidence=info["evidence"],
                    between_mean=float(np.mean([b[q] for q in qs])) if qs else None,
                    floor_mean=float(np.mean([f[q] for q in qs])) if qs else None,
                    excess=float(ex.mean()) if len(ex) else None, ci_low=lo, ci_high=hi,
                    exceeds=bool(lo is not None and lo > 0), votes=bool(votes), n_questions=len(qs),
                    n_between=int(len(vb)), n_floor=int(len(vf)), n_dropped_lang=n_drop,
                    per_question=[dict(question_id=q, between=float(b[q]), floor=float(f[q]), excess=float(b[q] - f[q])) for q in qs]))
            td_rows += mrows
            verdict, rule = verdict_from_rows(mrows, dialect, missing_emb)
            shift_rows.append(dict(model_tag=tag, contrast_id=cid, verdict=verdict, evidence=info["evidence"], rule=rule,
                                   floor_kind=info["floor_kind"], embed_backend=embed_backend,
                                   missing_embedders=missing_emb, relative=[]))

        # relative comparisons (explicit rows): other non-reference values vs the same reference, no floor
        for row in shift_rows:
            if row["model_tag"] != tag or not row["contrast_id"].endswith(":E@single"):
                continue
            p = schema.parse_contrast_id(row["contrast_id"])
            for other in (c for c in contrasts if c != row["contrast_id"] and c.endswith(f"-vs-{p['ref_value']}:E@single")
                          and c.startswith(p["attribute"] + ":")):
                ov = schema.parse_contrast_id(other)["value"]
                for m in dist:
                    b1, b2 = cache_between.get((row["contrast_id"], m), {}), cache_between.get((other, m), {})
                    qs = sorted(set(b1) & set(b2))
                    if len(qs) < 2:
                        continue
                    diff = np.array([b1[q] - b2[q] for q in qs])
                    lo, hi = _ci(diff, n_boot, seed)
                    row["relative"].append(dict(other_value=ov, method_id=m, excess_diff=float(diff.mean()), ci_low=lo, ci_high=hi))

    cols_td = ["model_tag", "contrast_id", "method_id", "family", "floor_kind", "evidence", "between_mean", "floor_mean", "excess",
               "ci_low", "ci_high", "exceeds", "votes", "n_questions", "n_between", "n_floor", "n_dropped_lang", "per_question"]
    td = pd.DataFrame(td_rows, columns=cols_td)
    ts = pd.DataFrame(shift_rows, columns=["model_tag", "contrast_id", "verdict", "evidence", "rule", "floor_kind", "embed_backend",
                                           "missing_embedders", "relative"])
    nf = pd.DataFrame(nf_rows, columns=["model_tag", "method_id", "floor_kind", "quantiles", "mean", "n", "per_question_mean"])
    for d in (td, ts, nf):
        d.attrs["embed_backend"] = embed_backend
    return td, ts, nf
