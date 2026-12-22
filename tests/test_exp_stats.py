"""The statistics of the Stage 9 analysis (ADR 0022, decisions 1, 6 and 11; src/experiments/stats.py), on
constructed data with known answers."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from allocation_helpers import NM  # noqa: F401,E402  (puts src on the path)
from allocation.core import cvar  # noqa: E402
from simulation.covalidate import j_pooled  # noqa: E402
from experiments import stats  # noqa: E402


def test_cvar_rows_equals_the_model_definition():
    rng = np.random.default_rng(1)
    for n in (1, 7, 20, 96, 1000):
        L = rng.lognormal(3, 1, size=(5, n))
        got = stats.cvar_rows(L, 0.95)
        want = [cvar(row, 0.95) for row in L]
        assert np.allclose(got, want, rtol=1e-12, atol=0)


def test_J_and_its_resampling_equal_the_stage8_formula():
    rng = np.random.default_rng(2)
    R, M = 12, 48
    C, Lam = rng.normal(1000, 50, (R, M)), rng.lognormal(3, 1, (R, M))
    assert stats.J(C, Lam) == pytest.approx(j_pooled(list(C), list(Lam), 1.0, 0.95), rel=1e-12)
    idx = rng.integers(0, R, (30, R))
    got = stats.J_resampled(C, Lam, idx)
    want = [j_pooled([C[i] for i in row], [Lam[i] for i in row], 1.0, 0.95) for row in idx]
    assert np.allclose(got, want, rtol=1e-12)
    old = stats.CHUNK_CELLS
    stats.CHUNK_CELLS = 1000                       # forces several chunks
    try:
        assert np.allclose(stats.J_resampled(C, Lam, idx), want, rtol=1e-12)
    finally:
        stats.CHUNK_CELLS = old


def test_bca_matches_scipy_on_a_mean():
    rng = np.random.default_rng(3)
    x = rng.lognormal(0, 1, 60)
    rs = stats.Resampler(60, B=20_000, seed=5)
    est, boot, jack = rs.mean(x)
    lo, hi = stats.bca(est, boot, jack)
    ref = sps.bootstrap((x,), np.mean, n_resamples=20_000, method="BCa", random_state=7).confidence_interval
    width = ref.high - ref.low
    assert abs(lo - ref.low) < 0.05 * width and abs(hi - ref.high) < 0.05 * width
    plo, phi = stats.percentile(boot)
    pref = sps.bootstrap((x,), np.mean, n_resamples=20_000, method="percentile", random_state=7).confidence_interval
    assert abs(plo - pref.low) < 0.05 * width and abs(phi - pref.high) < 0.05 * width


def test_bca_degenerate_cases():
    assert stats.bca(1.0, np.ones(100), np.ones(5)) == (1.0, 1.0)
    lo, hi = stats.bca(float("nan"), np.ones(10), np.ones(3))
    assert np.isnan(lo) and np.isnan(hi)


def test_p_value_formula():
    boot = np.array([-1.0, 0.0, 1.0, 2.0])
    assert stats.p_one_sided(boot, "+") == pytest.approx((1 + 2) / 5)
    assert stats.p_one_sided(boot, "-") == pytest.approx((1 + 3) / 5)
    assert stats.p_one_sided(np.ones(9999), "+") == pytest.approx(1 / 10_000)


def test_holm_textbook():
    p = {"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.005}
    out = stats.holm(p, alpha=0.05)
    assert out["H4"][0] == pytest.approx(0.02) and out["H1"][0] == pytest.approx(0.03)
    assert out["H3"][0] == pytest.approx(0.06) and out["H2"][0] == pytest.approx(0.06)
    assert [k for k, (_, r) in out.items() if r] == ["H4", "H1"] or {k for k, (_, r) in out.items() if r} == {"H4", "H1"}
    assert stats.iut([0.01, 0.2, 0.03]) == 0.2


def test_cluster_bootstrap_recovers_known_slopes():
    rng = np.random.default_rng(4)
    n = 128
    X = rng.uniform(0, 1, (n, 2))
    y = 0.5 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(0, 0.1, n)
    est, boot, jack = stats.cluster_boot(n, lambda ix: stats.ols(X[ix], y[ix]), B=2000)
    s1 = stats.summarise_coef(est, boot, jack, 1, "+")
    s2 = stats.summarise_coef(est, boot, jack, 2, "-")
    assert s1["lo"] < 2.0 < s1["hi"] and s2["lo"] < -1.0 < s2["hi"]
    assert s1["p"] < 0.001 and s2["p"] < 0.001
    null = rng.normal(0, 1, n)
    est, boot, jack = stats.cluster_boot(n, lambda ix: stats.ols(X[ix], null[ix]), B=2000)
    assert stats.summarise_coef(est, boot, jack, 1, "+")["p"] > 0.01


def test_classify_boundaries():
    assert stats.classify(-0.05, -0.02) == "better"
    assert stats.classify(0.02, 0.05) == "worse"
    assert stats.classify(-0.005, 0.009) == "equivalent"
    assert stats.classify(-0.02, 0.005) == "inconclusive"
    assert stats.classify(-0.01, 0.01) == "equivalent"
    assert stats.classify(float("nan"), 0.0) == "undefined"


def test_resampler_is_deterministic_and_shared():
    a, b = stats.Resampler(20, B=100), stats.Resampler(20, B=100)
    assert np.array_equal(a.idx, b.idx) and a.jack.shape == (20, 19)
