"""The post hoc exploratory analyses of Stage 10 (scripts/exploratory.py; ADR 0023): E1 recovers known
slopes on a constructed points table, and its J(P6) - J(P8) slope is the difference of the two; E2's closed-form
expectation of a triangular draw equals perturb.triangular's sample mean. Synthetic data only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import exploratory as ex  # noqa: E402
from simulation import perturb  # noqa: E402


def constructed_points(n=40, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        cv, mbar, rho, beta0, s = rng.random(), 1 + rng.random(), rng.random(), rng.random() / 2, 0.3 + rng.random() / 2
        j6 = 1000 + 50 * cv - 20 * mbar + 5 * rho
        j8 = 990 + 70 * cv - 10 * mbar + 5 * rho
        rows.append(dict(layer="C", arm="opus", infeasible="False", cv=cv, mbar=mbar, rho=rho, beta0=beta0, s_pool=s,
                         J_P6_base=j6, J_P8_base=j8, J_P6_L=j6, J_P8_L=j8))
    return rows


def test_e1_recovers_the_slopes():
    out = {(r["basis"], r["outcome"], r["regressor"]): r for r in ex.e1(constructed_points(), B=200)}
    assert out[("base", "J_P6", "cv")]["estimate"] == pytest.approx(50)
    assert out[("base", "J_P8", "cv")]["estimate"] == pytest.approx(70)
    assert out[("base", "J_P6 - J_P8", "cv")]["estimate"] == pytest.approx(-20)
    assert out[("base", "J_P6", "mbar")]["estimate"] == pytest.approx(-20)
    assert out[("base", "J_P6 - J_P8", "mbar")]["estimate"] == pytest.approx(-10)
    assert {r["variant"] for r in out.values()} == {"main"}


def test_triangular_expectation_matches_perturb():
    rng = np.random.default_rng(11)
    lo, mode, hi = np.array([0.0, 1.0, 2.0, 5.0]), np.array([0.0, 1.5, 2.0, 4.0]), np.array([0.3, 3.0, 2.0, 6.0])
    draws = np.mean([perturb.triangular(rng, lo, mode, hi) for _ in range(40000)], axis=0)
    expect = ex.expected_triangular(lo, mode, hi)
    assert expect[2] == 2.0                                             # a degenerate range keeps its value
    assert expect[3] == pytest.approx((4.0 + 6.0 + 4.0) / 3)           # a mode below the bounds widens the range
    assert np.allclose(draws, expect, rtol=0.01, atol=1e-3)
