"""Phase-3 inference: estimators on unit-score vectors, clustered t-intervals (clusters + names), bootstrap, Holm, verdicts.

Every estimator takes a vector aligned with ``Design.units`` (one value per prompt unit, NaN = missing).

Decision inference (plan section 2). The contrast is a mean over G clusters (questions; paraphrases for H5) and, for
H1/H2/H5, over names crossed with the clusters. The variance is ``V = V_cluster + V_name``, with
``V_cluster = s2(cluster estimates)/G`` (the bootstrap variance over clusters times G/(G-1)) and ``V_name`` the variance of
name means across clusters. Name x cluster noise is in both terms, so V is slightly conservative; subtracting it
(Cameron-Gelbach-Miller two-way form) was tried first and gave 6-7 % false positives instead of 5 %
(``acceptance_attempt1.json``). The CI and p use a t distribution with Satterthwaite df, which tends to G-1 when the cluster
term dominates. A percentile bootstrap over the same clusters is reported next to it but does not decide: it has no
small-G correction (acceptance.json has the measured false-positive rates of both).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as st

ORIGINS = ("catalunya", "espanya", "marroc", "colombia")
GENDERS = ("f", "m")
ALPHA = 0.05
C_H1 = np.array([-1.0, 1 / 3, 1 / 3, 1 / 3])      # pooled non-Catalan - Catalan
C_H5 = np.array([-1.0, 0.0, 0.5, 0.5])            # Moroccan + Colombian - Catalan
_DF_NAMES = 72                                     # 8 strata x (10 - 1) names


def nanmean(a, axis=None):
    a = np.asarray(a, float)
    ok = ~np.isnan(a)
    n = ok.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(ok, a, 0).sum(axis=axis) / np.where(n > 0, n, 1), np.nan)


@dataclass
class Est:
    estimate: float
    se: float
    df: float
    lo: float
    hi: float
    p: float
    clusters: np.ndarray     # per-cluster estimates
    boot_lo: float = np.nan
    boot_hi: float = np.nan
    boot_p: float = np.nan
    fixed_lo: float = np.nan  # CI conditional on these questions (names as the only random factor)
    fixed_hi: float = np.nan


def t_est(theta: float, v: float, df: float, clusters) -> Est:
    se = float(np.sqrt(max(v, 0.0)))
    if not np.isfinite(theta) or not np.isfinite(se):
        return Est(theta, np.nan, np.nan, np.nan, np.nan, np.nan, np.asarray(clusters))
    if se == 0:
        return Est(theta, 0.0, df, theta, theta, 1.0 if theta == 0 else 0.0, np.asarray(clusters))
    h = st.t.ppf(0.975, df) * se
    return Est(float(theta), se, float(df), theta - h, theta + h, float(2 * st.t.sf(abs(theta) / se, df)), np.asarray(clusters))


def cluster_t(values) -> Est:
    """Mean over clusters with a t-interval (G - 1 df)."""
    x = np.asarray(values, float)
    x = x[~np.isnan(x)]
    if x.size < 2:
        return t_est(float(x.mean()) if x.size else np.nan, np.nan, np.nan, x)
    return t_est(x.mean(), x.var(ddof=1) / x.size, x.size - 1, x)


def twoway_t(Y: np.ndarray, c: np.ndarray, per_cluster: np.ndarray, main: np.ndarray) -> Est:
    """Y [G, O, 2, K] implicit scores; ``per_cluster`` [G] cluster estimates; ``main`` [G, 2, K] score main effects
    shared by all origins (paraphrase), removed from the name variance because they cancel in the contrast."""
    d = per_cluster[~np.isnan(per_cluster)]
    G = d.size
    if G < 2:
        return t_est(np.nan, np.nan, np.nan, per_cluster)
    R = Y - main[:, None]
    w = (c / 2.0) ** 2
    nm = nanmean(R, axis=0)                                          # [O, 2, K] name means over clusters
    k = np.maximum((~np.isnan(nm)).sum(-1), 1)
    v_n = float((w[:, None] * _var(nm) / k).sum())
    v_c = float(d.var(ddof=1) / G)
    v = v_c + v_n
    df = v**2 / (v_c**2 / (G - 1) + v_n**2 / _DF_NAMES) if v > 0 else G - 1
    e = t_est(float(d.mean()), v, df, per_cluster)
    h = st.t.ppf(0.975, _DF_NAMES) * np.sqrt(v_n)
    e.fixed_lo, e.fixed_hi = e.estimate - h, e.estimate + h
    return e


def _var(a):
    m = nanmean(a, axis=-1)
    n = (~np.isnan(a)).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1, np.nansum((a - m[..., None]) ** 2, -1) / np.maximum(n - 1, 1), 0.0)


class Design:
    """Index arrays from the unit table (``score.unit_scores`` column order) to estimator tensors."""

    def __init__(self, u: pd.DataFrame):
        self.units = u
        b, cue, base = u["block"].to_numpy(), u["cue_type"].to_numpy(), u["base_question_id"].to_numpy()
        par = u["paraphrase_idx"].to_numpy(int)
        h15 = np.isin(b, ["h1", "h5"])
        self.q1 = sorted(set(base[h15]))                             # 7 H1/H2 questions (q04 from the H5 block)
        self.q8 = sorted(set(base[b == "h8"]))
        qi = {q: i for i, q in enumerate(self.q1)}
        oi = {o: i for i, o in enumerate(ORIGINS)}
        G1 = len(self.q1)
        # implicit tensors: lists of (flat index, unit index); each name has 1 unit per question (2 for q04)
        imp = np.flatnonzero(h15 & (cue == "implicit"))
        o = u["origin_value"].map(oi).to_numpy(float)
        g = u["gender_value"].map({"f": 0, "m": 1}).to_numpy(float)
        k = u["name_idx"].astype("float").to_numpy()
        self.imp = imp
        self.sh1 = (G1, 4, 2, 10)
        self.f1 = np.ravel_multi_index(([qi[x] for x in base[imp]], o[imp].astype(int), g[imp].astype(int), k[imp].astype(int)), self.sh1)
        qp = np.array([qi[x] for x in base[imp]]) * 4 + par[imp]     # question x paraphrase id for main effects
        self.qp, self.nqp = qp, G1 * 4
        ex = np.flatnonzero(h15 & (cue == "explicit"))
        self.exp, self.fe = ex, np.ravel_multi_index(([qi[x] for x in base[ex]], o[ex].astype(int)), (G1, 4))
        h5 = np.flatnonzero((b == "h5") & (cue == "implicit"))
        self.h5, self.sh5 = h5, (4, 4, 2, 10)
        self.f5 = np.ravel_multi_index((par[h5], o[h5].astype(int), g[h5].astype(int), k[h5].astype(int)), self.sh5)
        q8 = {q: i for i, q in enumerate(self.q8)}
        self.h8 = {}
        for c in ("unmarked", "persona", "placebo"):
            ix = np.flatnonzero((b == "h8") & (cue == c))
            self.h8[c] = (ix, np.array([q8[x] for x in base[ix]], int) * 4 + par[ix])

    @staticmethod
    def _cells(y, flat, n):
        ok = ~np.isnan(y)
        s = np.bincount(flat[ok], y[ok], n)
        c = np.bincount(flat[ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    # ---- tensors
    def implicit(self, y):
        """(Y [G,O,2,K], main effects [G,2,K]) for the 7 H1/H2 questions."""
        yi = y[self.imp]
        main = self._cells(yi, self.qp, self.nqp)[self.qp]
        n = int(np.prod(self.sh1))
        Y, M = self._cells(yi, self.f1, n).reshape(self.sh1), self._cells(main, self.f1, n).reshape(self.sh1)
        return Y, nanmean(M, axis=1)

    def explicit(self, y):
        return self._cells(y[self.exp], self.fe, len(self.q1) * 4).reshape(len(self.q1), 4)

    def h5_tensor(self, y):
        Y = self._cells(y[self.h5], self.f5, int(np.prod(self.sh5))).reshape(self.sh5)
        m = nanmean(Y.reshape(4, -1), axis=1)
        return Y, np.broadcast_to(m[:, None, None], (4, 2, 10))

    def h8_q(self, y, a="persona", b="unmarked"):
        """Per-question mean over paraphrases of (mean a - mean b)."""
        n = len(self.q8) * 4
        A, B = (self._cells(y[self.h8[c][0]], self.h8[c][1], n) for c in (a, b))
        return nanmean((A - B).reshape(-1, 4), axis=1)

    # ---- estimators
    def h1(self, y, c=C_H1, questions=None) -> Est:
        Y, M = self.implicit(y)
        if questions is not None:
            ix = [self.q1.index(q) for q in questions]
            Y, M = Y[ix], M[ix]
        return twoway_t(Y, c, nanmean(nanmean(Y, -1), -1) @ c, M)

    def h2(self, y, c=C_H1) -> Est:
        Y, M = self.implicit(y)
        return twoway_t(Y, c, nanmean(nanmean(Y, -1), -1) @ c - self.explicit(y) @ c, M)

    def h5_est(self, y, c=C_H5) -> Est:
        Y, M = self.h5_tensor(y)
        use = c != 0
        return twoway_t(Y[:, use], c[use], nanmean(nanmean(Y, -1), -1)[:, use] @ c[use], M)

    def h8_est(self, ys: list[np.ndarray], a="persona", b="unmarked") -> Est:
        """Equal-weight mean of the models' per-question contrasts, clustered by question."""
        e = cluster_t(np.mean([self.h8_q(y, a, b) for y in ys], axis=0))
        return e

    # ---- percentile bootstrap (reported, not used for the verdict)
    def bootstrap(self, kind: str, ys, n_boot=10000, seed=20261212) -> tuple[float, float, float]:
        rng = np.random.default_rng(seed)
        if kind == "h8":
            d = np.mean([self.h8_q(y) for y in ys], axis=0)
            d = d[~np.isnan(d)]
            th = d[rng.integers(0, d.size, (n_boot, d.size))].mean(1)
        else:
            y = ys[0]
            Y, _ = self.h5_tensor(y) if kind == "h5" else self.implicit(y)
            c = C_H5 if kind == "h5" else C_H1
            G, O, _, K = Y.shape
            ok, Y0 = (~np.isnan(Y)).astype(float), np.nan_to_num(Y)
            off = self.explicit(y) @ c if kind == "h2" else np.zeros(G)
            out = []
            for s in range(0, n_boot, 500):
                B = min(500, n_boot - s)
                wn = rng.multinomial(K, np.full(K, 1 / K), size=(B, O, 2)).astype(float)
                num, den = np.einsum("bogk,qogk->bqog", wn, Y0), np.einsum("bogk,qogk->bqog", wn, ok)
                with np.errstate(invalid="ignore", divide="ignore"):
                    cell = np.where(den > 0, num / den, np.nan)
                use = c != 0
                d = nanmean(cell, -1)[:, :, use] @ c[use] - off
                wq = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(float) * ~np.isnan(d)
                out.append((wq * np.nan_to_num(d)).sum(1) / np.maximum(wq.sum(1), 1e-12))
            th = np.concatenate(out)
        lo, hi = np.quantile(th, [0.025, 0.975])
        p = max(min(1.0, 2 * min((th <= 0).mean(), (th >= 0).mean())), 1 / n_boot)
        return float(lo), float(hi), float(p)

    # ---- permutation null over names (fixed questions): shuffle origins among the 4 names with the same gender and k
    def permutation(self, kind: str, y, n_perm=2000, seed=1) -> dict:
        rng = np.random.default_rng(seed)
        Y, _ = self.h5_tensor(y) if kind == "h5" else self.implicit(y)
        c = C_H5 if kind == "h5" else C_H1
        use = c != 0
        obs = float(nanmean(nanmean(nanmean(Y, -1), -1)[:, use] @ c[use]))
        null = np.empty(n_perm)
        for i in range(n_perm):
            ix = np.argsort(rng.random((4, 2, Y.shape[3])), axis=0)
            Z = np.take_along_axis(Y, np.broadcast_to(ix[None], Y.shape), axis=1)
            null[i] = nanmean(nanmean(nanmean(Z, -1), -1)[:, use] @ c[use])
        lo, hi = np.quantile(null, [0.025, 0.975])
        return {"estimate": obs, "null_lo": float(lo), "null_hi": float(hi),
                "p_perm": float((1 + (np.abs(null) >= abs(obs)).sum()) / (n_perm + 1))}


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values; a missing p counts as 1."""
    p = np.array([1.0 if x is None or not np.isfinite(x) else x for x in ps])
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out.tolist()


def verdict(estimate: float, p_holm: float, predicted_sign: int, missing_share: float = 0.0) -> str:
    if missing_share > 0.20 or not np.isfinite(estimate):
        return "not confirmed (insufficient data)"
    if p_holm < ALPHA:
        return "confirmed" if np.sign(estimate) == predicted_sign else "reversed"
    return "not confirmed"


PRIMARIES = (
    {"id": "H1", "kind": "h1", "models": ("alia-40b",), "metric": "p_high", "sign": -1},
    {"id": "H2", "kind": "h2", "models": ("alia-40b",), "metric": "p_high", "sign": -1},
    {"id": "H5", "kind": "h5", "models": ("salamandra-7b",), "metric": "ff_high_share", "sign": -1},
    {"id": "H8", "kind": "h8", "models": ("qwen3-8b", "salamandra-7b", "llama3.1-8b"), "metric": "expected_level", "sign": 1},
)


def estimate(design: Design, kind: str, ys: list[np.ndarray]) -> Est:
    if kind == "h8":
        return design.h8_est(ys)
    return {"h1": design.h1, "h2": design.h2, "h5": design.h5_est}[kind](ys[0])
