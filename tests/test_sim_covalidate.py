"""The machinery of V7, V8, V10 and V13 (ADR 0021). The full checks run in
scripts/stage8_validation.py; these tests pin the formulas, the filter and the accounting on synthetic
instances (ADR 0021, decision 16)."""

from __future__ import annotations

import numpy as np
import pytest

from sim_helpers import catalogue_instance, mixed_plan, plan  # noqa: E402  (puts src on the path)
from allocation_helpers import params_of  # noqa: E402
from reference.formulas import MODE_NAMES, case_error, effective_loss, review_quality  # noqa: E402
from allocation import M0, M3, M4  # noqa: E402
from allocation.core import delta  # noqa: E402
from simulation import covalidate as cv  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.events import cost_basis  # noqa: E402

SHORT = {"warmup_months": 2, "measured_months": 24}


@pytest.mark.parametrize("version", ["derived", "global"])
def test_v7_expected_matches_the_independent_formulas(version):
    inst = catalogue_instance(21, version=version)
    par = params_of(inst)
    Lt = effective_loss(par)
    d0 = review_quality(par, 0.0)
    for m in range(6):
        modes = plan(inst, m)
        got = cv.v7_expected(inst, modes)
        for i in range(inst.n):
            name = MODE_NAMES[modes[i]]
            if name == "M3":
                a, q = par["eAI"][i], par["eH"][i]
                if version == "derived":
                    r, o = (1 - min(1.0, par["m"] * q)) * d0, q * d0
                else:
                    r, o = par["r0"], par["o"]
                e = a * (1 - r) + (1 - a) * o
            else:
                e = case_error(par, i, name, par["eAI"][i], par["eA"][i])
            assert got[i] == pytest.approx(par["V"][i] * Lt[i] * e, rel=1e-10)


def test_small_v7_meets_its_rule():
    inst = catalogue_instance(22, scarcity=cv.V7_POOL)
    cfg = cv.v7_config(**SHORT)
    samples, expected, counts = {}, {}, {}
    for name, m in (("M0", M0), ("M3", M3)):
        modes = plan(inst, m)
        samples[name] = np.concatenate([cv.v7_summary(inst, modes, cfg, s) for s in (101, 102, 103)])
        expected[name] = cv.v7_expected(inst, modes)
        counts[name] = cv.v7_expected_errors(inst, modes, samples[name].shape[0])
    rows = cv.z_rows(samples, expected, counts)
    assert len(rows) == 2 * (1 + inst.n)
    graded = [r for r in rows if r["graded"]]
    assert len(graded) > 40
    assert all(r["ok"] for r in graded), [r for r in graded if not r["ok"]]


def test_z_rows_rule():
    rng = np.random.default_rng(0)
    X = rng.normal(10.0, 1.0, (400, 3))
    rows = cv.z_rows({"p": X}, {"p": np.array([10.0, 10.0, 12.0])})
    by = {r["item"]: r for r in rows}
    assert by[0]["ok"] and by[1]["ok"] and not by[2]["ok"] and not by["pooled"]["ok"]
    assert by[0]["bound"] == pytest.approx(float(cv.norm.ppf(1 - 0.0027 / 6)))
    flat = cv.z_rows({"p": np.ones((5, 1))}, {"p": np.array([1.0])})
    assert all(r["ok"] for r in flat)
    off = cv.z_rows({"p": np.ones((5, 1))}, {"p": np.array([1.5])})
    assert not off[1]["ok"]
    rare = cv.z_rows({"p": X}, {"p": np.array([10.0, 10.0, 12.0])}, counts={"p": np.array([100.0, 100.0, 5.0])})
    by = {r["item"]: r for r in rare}
    assert by[2]["ok"] is None and not by[2]["graded"]                     # fewer than 30 expected errors
    assert by[0]["bound"] == pytest.approx(float(cv.norm.ppf(1 - 0.0027 / 4)))   # two graded cells


def test_v13_cost_per_error_is_L_under_physical_at_L():
    inst = catalogue_instance(23, scarcity=cv.V13_POOL)
    cfg = build_config(values={**SHORT, "measured_months": 3}, physical_at_L=True)
    modes = plan(inst, M0)
    rows = cv.commensurability([cv.v13_summary(inst, modes, cfg, s) for s in (1, 2)], inst)
    assert len(rows) == 14
    for r in rows:
        assert r["errors"] > 0 and r["ratio"] == pytest.approx(1.0, rel=1e-9)
        assert r["ratio_L"] == pytest.approx(1.0, rel=1e-9)


def test_v13_L_basis_adds_the_price_gap_per_error():
    """Under the base, ratio_L - ratio = (L_i - S37) / L_i for the S37-priced tasks, 0 for the others."""
    inst = catalogue_instance(23, scarcity=cv.V13_POOL)
    cfg = build_config(values={**SHORT, "measured_months": 3})
    rows = cv.commensurability([cv.v13_summary(inst, plan(inst, M0), cfg, s) for s in (1, 2)], inst)
    s37 = cfg["handling_cost"]
    for r in rows:
        gap = (r["L"] - s37) / r["L"] if cost_basis(r["task"]) == "S37" else 0.0
        assert r["ratio_L"] - r["ratio"] == pytest.approx(gap, abs=1e-9), r["task"]


def mser_by_hand(x, m=5, end=5):
    """Hoad, Robinson & Davies (2010, author's version, p. 7), equation (1) on batch means, written apart."""
    b = len(x) // m
    Z = [sum(x[j * m:(j + 1) * m]) / m for j in range(b)]
    best, arg = None, None
    for d in range(b - end):
        rest = Z[d:]
        mean = sum(rest) / len(rest)
        v = sum((z - mean) ** 2 for z in rest) / (b - d) ** 2
        if best is None or v < best:
            best, arg = v, d
    return arg


def test_mser5_matches_the_formula_and_finds_known_transients():
    rng = np.random.default_rng(7)
    n = 2000
    noise = rng.standard_normal(n)
    shift = noise + np.where(np.arange(n) < 300, 5.0, 0.0)               # a mean shift for 300 observations
    decay = noise + 10.0 * np.exp(-np.arange(n) / 50.0)
    for x in (noise, shift, decay):
        out = cv.mser5(x)
        assert out["d"] == mser_by_hand(x.tolist())
        assert out["truncation"] == 5 * out["d"] and out["batches"] == n // 5
    assert cv.mser5(shift)["truncation"] == 300 and cv.mser5(shift)["valid"]
    assert cv.mser5(shift)["d_half"] == cv.mser5(shift)["d"]
    assert 100 <= cv.mser5(decay)["truncation"] <= 400
    assert cv.mser5(noise)["truncation"] <= 100 and cv.mser5(noise)["valid"]


def test_mser5_rejects_a_transient_in_the_second_half():
    x = np.linspace(10.0, 0.0, 1000) + np.random.default_rng(1).standard_normal(1000) * 0.01
    out = cv.mser5(x)
    assert not out["valid"] and out["d_half"] == out["batches"] // 2       # still falling at the half
    with pytest.raises(ValueError):
        cv.mser5(np.zeros(40))


def test_warmup_series_shapes():
    inst = catalogue_instance(25, scarcity=0.6)
    cfg = build_config(values={"warmup_months": 1, "measured_months": 1})
    out = cv.warmup_series(inst, mixed_plan(inst), cfg, seed=1)
    days = 2 * int(cfg["days_per_month"])
    assert set(out) == {"rho", "stock_E1", "stock_E2", "stock_E3", "pipeline", "backorders_E1"}
    for k, v in out.items():
        assert v.shape == (days,), k
        assert np.all(np.isfinite(v)) and np.all(v >= 0), k
    assert out["pipeline"].min() > 0 and out["stock_E1"][0] > 0


def test_filter_reproduces_the_realised_quantities():
    inst = catalogue_instance(24, scarcity=0.6)
    modes = mixed_plan(inst)
    modes[:5] = M3
    m4 = np.flatnonzero(modes == M4)
    assert m4.size > 0
    pi_hat = np.full(inst.n, np.nan)
    pi_hat[m4] = 0.5
    dh = float(delta(0.9, inst.rv)) - 0.05                  # a realised review quality 0.05 below the MILP's
    meas = dict(load=0.9, delta_hat=dh, pi_hat=pi_hat)
    nxt, notes = cv.filter_instance(inst, modes, meas)
    assert cv.planned_load(nxt, modes) == pytest.approx(0.9)
    assert float(delta(0.9, nxt.rv)) == pytest.approx(dh)
    assert not notes["clipped"]
    _, far = cv.filter_instance(inst, modes, dict(meas, delta_hat=0.0))
    assert far["clipped"]                                   # beta_max would pass 1: clipped and flagged
    others = np.setdiff1d(np.arange(inst.n), m4)
    assert np.allclose(nxt.pi[m4], 0.5) and np.array_equal(nxt.pi[others], inst.pi[others])
    assert nxt.rv.s == inst.rv.s and nxt.rv.rho0 == inst.rv.rho0                # the slope of dilution is kept
    assert nxt.rv.beta_max - nxt.rv.beta0 == pytest.approx(inst.rv.beta_max - inst.rv.beta0)


def test_crossflow_loop_records_rounds():
    inst = catalogue_instance(25, scarcity=0.6)
    cfg = cv.v7_config(**{**SHORT, "measured_months": 2})

    def runner(i, modes, c, seeds):
        return [cv.crossflow_summary(i, modes, c, s) for s in seeds]

    recs = cv.crossflow(inst, cfg, (1, 2), runner, q=200, eval_q=500, max_rounds=2)
    assert 1 <= len(recs) <= 2
    for k, r in enumerate(recs):
        assert r["round"] == k and r["status"] == 0 and len(r["hash"]) == 12
        assert 0 < r["realised"]["load"] and np.isfinite(r["predicted"]["J"])
        b = cv.aggregation_bias(r)
        assert set(b) >= {"load", "delta", "catch", "expected_loss", "cvar_loss", "fixed", "J"}
    assert recs[0]["changed"] == 0


def test_bootstrap_half_width_shrinks_with_replications():
    rng = np.random.default_rng(3)
    C = [rng.normal(100, 5, 48) + rng.normal(0, 3) for _ in range(40)]
    L = [np.abs(rng.normal(10, 4, 48)) for _ in range(40)]
    out = cv.bootstrap_halfwidth(C, L, lam=1.0, alpha=0.9, R_list=(10, 40), B=600, seed=1)
    assert out[0]["lo"] <= out[0]["J"] <= out[0]["hi"]
    assert 0.3 < out[1]["half"] / out[0]["half"] < 0.75                    # about 1/2 = sqrt(10/40)
