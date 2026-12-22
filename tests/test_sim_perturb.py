"""Misspecification: the true parameters of a replication (ADR 0021, decision 12, point 8).

The checks read the Stage 4-6 ranges only to test the draws' bounds and rules; no allocation, cost or policy
result is computed (ADR 0020, decision 9)."""

from __future__ import annotations

import numpy as np
import pytest

from sim_helpers import TASKS  # noqa: E402,F401  (puts src on the path)
from allocation.data import build_instance  # noqa: E402
from simulation.perturb import ARRAYS, FIXED, triangular, true_instance  # noqa: E402


def test_triangular_draws():
    rng = np.random.default_rng(0)
    x = triangular(rng, np.full(200_000, 1.0), np.full(200_000, 2.0), np.full(200_000, 6.0))
    assert x.min() >= 1.0 and x.max() <= 6.0
    assert x.mean() == pytest.approx(3.0, abs=0.02)                 # (1 + 2 + 6) / 3, SE about 0.0025
    same = triangular(rng, np.array([2.0, 5.0]), np.array([2.0, 5.0]), np.array([2.0, 5.0]))
    assert same.tolist() == [2.0, 5.0]
    swapped = triangular(np.random.default_rng(1), np.array([4.0]), np.array([3.0]), np.array([1.0]))
    assert 1.0 <= swapped[0] <= 4.0


@pytest.fixture(scope="module")
def drawn():
    kw = dict(regime={"family": "classification"})
    true, d = true_instance("opus", 3, **kw)
    base = build_instance("opus", **kw)
    lo = build_instance("opus", levels={"*": "low"}, **kw)
    hi = build_instance("opus", levels={"*": "high"}, **kw)
    return true, d, base, lo, hi


def test_draws_lie_within_the_ranges(drawn):
    true, d, base, lo, hi = drawn
    for name in ARRAYS:
        a, b = getattr(lo, name), getattr(hi, name)
        lo_, hi_ = np.minimum(np.minimum(a, b), getattr(base, name)), np.maximum(np.maximum(a, b), getattr(base, name))
        assert np.all(d[name] >= np.floor(lo_) - 1e-12) and np.all(d[name] <= np.ceil(hi_) + 1e-12), name
        assert np.allclose(getattr(true, name), d[name]), name
    links = base.P > 0
    assert np.array_equal(true.P > 0, links)
    assert np.all(true.P[links] >= np.minimum(lo.P, hi.P)[links] - 1e-12)
    assert np.all(true.P[links] <= np.maximum(lo.P, hi.P)[links] + 1e-12)
    assert np.all(true.F >= np.minimum(lo.F, hi.F) - 1e-12) and np.all(true.F <= np.maximum(lo.F, hi.F) + 1e-12)
    assert true.regime is not None and lo.regime is not None and hi.regime is not None
    assert min(lo.regime.chi, hi.regime.chi) <= true.regime.chi <= max(lo.regime.chi, hi.regime.chi)
    assert np.array_equal(true.V, np.rint(true.V))


def test_design_constants_and_capacity_stay_nominal(drawn):
    true, d, base, lo, hi = drawn
    for name in FIXED:
        assert getattr(true, name) == getattr(base, name)
    assert true.H == pytest.approx(base.H, rel=1e-12)              # the planner knows its staff
    assert np.all(np.isfinite(true.Lt))                            # spectral radius of P below 1
    assert true.task_ids == base.task_ids and np.array_equal(true.feasible, base.feasible)


def test_draws_are_deterministic_per_seed(drawn):
    true, d, *_ = drawn
    again, d2 = true_instance("opus", 3, regime={"family": "classification"})
    assert again.hash() == true.hash()
    other, _ = true_instance("opus", 4, regime={"family": "classification"})
    assert other.hash() != true.hash()


# ---- dependence (ADR 0021) ----------------------------------------------------
def tri_cdf(x, a, c, b):
    """The triangular distribution function, written apart from the inverse in perturb.py."""
    left = (x - a) ** 2 / ((b - a) * (c - a)) if c > a else 0.0
    right = 1.0 - (b - x) ** 2 / ((b - a) * (b - c)) if b > c else 1.0
    return left if x <= c else right


def test_shared_uniform_keeps_the_stream_position():
    lo, mode, hi = np.full(7, 1.0), np.full(7, 2.0), np.linspace(3.0, 9.0, 7)
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    ind = triangular(r1, lo, mode, hi)
    com = triangular(r2, lo, mode, hi, shared=True)
    assert r1.random() == r2.random()                                   # the same number of uniforms used
    assert ind[0] == com[0]                                             # the class uses the first uniform
    q = [tri_cdf(x, 1.0, 2.0, h) for x, h in zip(com, hi)]
    assert np.allclose(q, q[0], atol=1e-12)
    assert not np.allclose([tri_cdf(x, 1.0, 2.0, h) for x, h in zip(ind, hi)], q[0])


def test_independent_design_is_the_default(drawn):
    true, d, *_ = drawn
    again, _ = true_instance("opus", 3, regime={"family": "classification"}, dependence="independent")
    assert again.hash() == true.hash()
    with pytest.raises(ValueError):
        true_instance("opus", 3, dependence="copula")


def test_class_design_puts_each_class_at_one_quantile(drawn):
    _, d_ind, base, lo, hi = drawn
    true, d = true_instance("opus", 3, regime={"family": "classification"}, dependence="class")
    for name in ("L", "eAI", "h0", "phi"):
        a_, b_ = np.minimum(getattr(lo, name), getattr(hi, name)), np.maximum(getattr(lo, name), getattr(hi, name))
        c_ = np.clip(getattr(base, name), a_, b_)
        a_, b_ = np.minimum(a_, c_), np.maximum(b_, c_)
        live = b_ > a_
        q = np.array([tri_cdf(x, a, c, b) for x, a, c, b in zip(d[name][live], a_[live], c_[live], b_[live])])
        assert live.sum() > 1 and np.allclose(q, q[0], atol=1e-9), name
        assert not np.allclose(d[name], d_ind[name]), name
    links = base.P > 0
    assert np.all(true.P[links] >= np.minimum(lo.P, hi.P)[links] - 1e-12)
    assert np.all(true.P[links] <= np.maximum(lo.P, hi.P)[links] + 1e-12)
    for name in FIXED:
        assert getattr(true, name) == getattr(base, name)
    assert true.H == pytest.approx(base.H, rel=1e-12)
