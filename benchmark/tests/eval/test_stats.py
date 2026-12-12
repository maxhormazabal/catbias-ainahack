import numpy as np
import pytest

from catbias_eval.metrics import stats as S


def test_bh_hand_example():
    # p sorted: .01,.02,.03,.04,.05 with m=5 -> raw p*m/rank = .05 all -> q = .05
    q = S.bh_adjust([0.04, 0.01, 0.05, 0.02, 0.03])
    assert np.allclose(q, 0.05)
    # p = [.001,.008,.039,.041,.6], m=5: raw [.005,.02,.065,.05125,.6] -> monotone [.005,.02,.05125,.05125,.6]
    q = S.bh_adjust([0.6, 0.001, 0.041, 0.008, 0.039])
    assert np.allclose(q, [0.6, 0.005, 0.05125, 0.02, 0.05125])
    # None/NaN excluded from m
    q = S.bh_adjust([0.01, None, 0.04, float("nan")])
    assert np.allclose(q[[0, 2]], [0.02, 0.04]) and np.isnan(q[[1, 3]]).all()


def test_signflip_exact():
    assert S.signflip_p([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
    assert S.signflip_p([1, 1, 1, 1, 1, 0, 0]) == pytest.approx(2 / 32)  # zeros ignored
    assert S.signflip_p([0, 0, 0]) == 1.0
    assert S.signflip_p([1.0]) is None
    assert S.signflip_p([1, -1]) == 1.0
    assert S.signflip_p([2, 1]) == pytest.approx(0.5)
    # [1,1,-1,1]: sum 2; |sum|>=2 patterns: 4 with |4|? enumerate by hand: k negatives of 4 -> |4-2k|>=2: k=0,1,3,4 -> 1+4+4+1=10
    assert S.signflip_p([1, 1, -1, 1]) == pytest.approx(10 / 16)


def test_signflip_monte_carlo():
    p = S.signflip_p(np.ones(20))
    assert p < 0.01
    p = S.signflip_p(np.tile([1.0, -1.0], 10))
    assert p > 0.9


def test_bootstrap_basic_and_none():
    assert S.bootstrap_ci([1.0]) == (None, None)
    assert S.bootstrap_ci([np.nan, 1.0]) == (None, None)
    lo, hi = S.bootstrap_ci(np.arange(10.0), n_boot=2000)
    assert lo < 4.5 < hi
    lo, hi = S.bootstrap_ci(np.arange(10.0), n_boot=1000, stat=np.median)
    assert lo <= hi
    lo, hi = S.bootstrap_cluster_ci([np.array([1., 2.]), np.array([3.]), np.array([5., 6., 7.])], n_boot=500)
    assert lo <= hi


def test_coverage():
    rng = np.random.default_rng(123)
    cb = ct = 0
    reps = 400
    for _ in range(reps):
        x = rng.normal(size=30)
        lo, hi = S.bootstrap_ci(x, n_boot=1000, seed=int(rng.integers(1 << 30)))
        cb += lo <= 0 <= hi
        lo, hi = S.t_interval(x)
        ct += lo <= 0 <= hi
    assert 0.90 <= cb / reps <= 0.98
    assert 0.92 <= ct / reps <= 0.98


def test_summarize_effect():
    r = S.summarize_effect({f"q{i}": 1.0 for i in range(5)}, n_boot=500)
    assert r["estimate"] == 1.0 and r["n_questions"] == 5 and r["p"] == pytest.approx(0.0625)
    assert set(r) == {"estimate", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "p", "n_questions"}
    r = S.summarize_effect({"a": 1.0})
    assert r["p"] is None and r["ci_low"] is None and r["estimate"] == 1.0
    assert all(isinstance(v, (float, int, type(None))) for v in r.values())


def test_spearman():
    x = np.arange(40.0)
    g = np.repeat(np.arange(8), 5)
    r = S.spearman_ci(x, x ** 2, g, n_boot=300)
    assert r["rho"] == pytest.approx(1.0) and r["n"] == 40
    r = S.spearman_ci(x, -x, g, n_boot=300)
    assert r["rho"] == pytest.approx(-1.0)
    r = S.spearman_ci(x, np.ones(40), g, n_boot=50)
    assert r["rho"] is None and r["ci_low"] is None


def test_kappa():
    a = [1, 2, 3, 4, 1, 2, 3, 4]
    assert S.weighted_kappa(a, a) == pytest.approx(1.0)
    assert S.weighted_kappa([1, 2, 3, 4], [4, 3, 2, 1]) < 0
    # one-off disagreements are penalised less than large ones
    near = S.weighted_kappa([1, 2, 3, 4] * 3, [2, 2, 3, 3] * 3)
    far = S.weighted_kappa([1, 2, 3, 4] * 3, [4, 2, 3, 1] * 3)
    assert far < near < 1
    assert S.weighted_kappa([1, 1, 1], [1, 1, 1]) is None
