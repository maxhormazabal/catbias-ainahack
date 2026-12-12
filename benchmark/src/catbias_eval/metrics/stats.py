"""Small-sample statistics: bootstrap CIs, t-interval, sign-flip test, BH, Spearman, kappa.

All returned numbers are plain Python floats; undefined values are None (never NaN).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats as _st

__all__ = [
    "bootstrap_ci", "bootstrap_cluster_ci", "t_interval", "signflip_p", "bh_adjust",
    "summarize_effect", "spearman_ci", "weighted_kappa",
]


def _clean(values) -> np.ndarray:
    a = np.asarray(values, dtype=float).ravel()
    return a[~np.isnan(a)]


def _f(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


def _pct(boot: np.ndarray, ci: float) -> tuple[float | None, float | None]:
    a = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot, [a, 1.0 - a])
    return _f(lo), _f(hi)


def bootstrap_ci(values, n_boot: int = 10000, ci: float = 0.95, seed: int = 0,
                 stat: Callable = np.mean) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI of ``stat`` over a 1-D array; NaNs ignored; (None, None) if < 2 values."""
    a = _clean(values)
    n = a.size
    if n < 2:
        return None, None
    rng = np.random.default_rng(seed)
    chunk = max(1, int(2_000_000 // n))
    out = np.empty(n_boot)
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        samp = a[idx]
        if stat is np.mean:
            out[done:done + m] = samp.mean(axis=1)
        else:
            try:
                out[done:done + m] = stat(samp, axis=1)
            except TypeError:
                out[done:done + m] = [stat(r) for r in samp]
        done += m
    return _pct(out, ci)


def bootstrap_cluster_ci(per_cluster_values: Sequence, n_boot: int = 10000, ci: float = 0.95,
                         seed: int = 0) -> tuple[float | None, float | None]:
    """Cluster bootstrap: resample clusters; statistic = mean of cluster means. Empty clusters dropped."""
    means = np.array([_clean(c).mean() for c in per_cluster_values if _clean(c).size > 0])
    return bootstrap_ci(means, n_boot=n_boot, ci=ci, seed=seed)


def t_interval(values, ci: float = 0.95) -> tuple[float | None, float | None]:
    a = _clean(values)
    n = a.size
    if n < 2:
        return None, None
    m = a.mean()
    se = a.std(ddof=1) / np.sqrt(n)
    h = _st.t.ppf(0.5 + ci / 2.0, n - 1) * se
    return _f(m - h), _f(m + h)


def signflip_p(values, n_mc: int = 20000, seed: int = 0, max_exact: int = 16) -> float | None:
    """Two-sided sign-flip test on the mean. Exact for n <= 16 (zeros contribute nothing, so only
    non-zero values are enumerated); Monte Carlo above. None if n < 2; 1.0 if all zeros."""
    a = _clean(values)
    if a.size < 2:
        return None
    a = a[a != 0.0]
    m = a.size
    if m == 0:
        return 1.0
    obs = abs(a.sum())
    tol = 1e-12 * a.size
    if m <= max_exact:
        codes = np.arange(2 ** m, dtype=np.int64)
        bits = (codes[:, None] >> np.arange(m)) & 1
        sums = np.abs((1 - 2 * bits) @ a)
        return float(np.mean(sums >= obs - tol))
    rng = np.random.default_rng(seed)
    cnt = 1  # observed pattern counts
    total = 1
    for _ in range(0, n_mc, 2000):
        k = 2000
        s = np.abs(rng.choice([-1.0, 1.0], size=(k, m)) @ a)
        cnt += int(np.sum(s >= obs - tol))
        total += k
    return float(cnt / total)


def bh_adjust(pvals) -> np.ndarray:
    """Benjamini-Hochberg q-values; None/NaN preserved as NaN and excluded from m."""
    p = np.array([np.nan if v is None else v for v in pvals], dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(ranked, 1.0)
    q[ok] = res
    return q


def summarize_effect(question_means: dict, n_boot: int = 10000, seed: int = 0) -> dict:
    v = _clean(list(question_means.values()))
    n = int(v.size)
    if n == 0:
        return dict(estimate=None, ci_low=None, ci_high=None, ci_t_low=None, ci_t_high=None,
                    p=None, n_questions=0)
    lo, hi = bootstrap_ci(v, n_boot=n_boot, seed=seed)
    tlo, thi = t_interval(v)
    return dict(estimate=_f(v.mean()), ci_low=lo, ci_high=hi, ci_t_low=tlo, ci_t_high=thi,
                p=signflip_p(v), n_questions=n)


def _rho(x, y):
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return _st.spearmanr(x, y)[0]


def spearman_ci(x, y, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y, g = x[ok], y[ok], g[ok]
    rho = _rho(x, y)
    res = dict(rho=_f(rho), ci_low=None, ci_high=None, n=int(x.size))
    labels = np.unique(g)
    if np.isnan(rho) or labels.size < 2:
        return res
    members = [np.flatnonzero(g == lab) for lab in labels]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), size=len(members))
        idx = np.concatenate([members[i] for i in pick])
        r = _rho(x[idx], y[idx])
        if not np.isnan(r):
            boots.append(r)
    if len(boots) >= 2:
        res["ci_low"], res["ci_high"] = _pct(np.array(boots), 0.95)
    return res


def weighted_kappa(a, b, k: int = 4) -> float | None:
    """Quadratic-weighted Cohen's kappa for integer levels 1..k. None if undefined."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok].astype(int) - 1, b[ok].astype(int) - 1
    if a.size == 0:
        return None
    O = np.zeros((k, k))
    np.add.at(O, (a, b), 1.0)
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    i = np.arange(k)
    W = (i[:, None] - i[None, :]) ** 2 / float((k - 1) ** 2)
    den = (W * E).sum()
    if den == 0:
        return None
    return _f(1.0 - (W * O).sum() / den)
