"""Physical chain of the simulator (ADR 0021, decisions 3 and 15; the simulator specification in online supplement S4).

The checks V1-V3 of ADR 0021 decision 15 run the chain alone (open gates, no task errors, untruncated
orders, deterministic lead times), where the analytic results of Holland & Sodhi (2004) hold:
- V1, degenerate: i.i.d. demand and the forecast equal to the known mean, so orders equal demand;
- V2, analytic: AR(1) demand and the shared forecast; each echelon's order variance is the core variance
  of Holland & Sodhi (2004, p. 255) with its cumulative protection period, within 5%; 20,000 weeks;
- V3, other models: i.i.d. order deviations of size E at E2, five levels of E, 40,000 weeks each
  (Holland & Sodhi, pp. 256-259).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simulation import rng  # noqa: E402
from simulation.config import build_config, read_assumptions  # noqa: E402
from simulation.demand import core_order_variance, demand_path, forecast_error_sd  # noqa: E402
from simulation.inventory import (E1, E2, E3, Chain, offsets, protection_weeks, run_chain,  # noqa: E402
                                  safety_stocks)

ANALYTIC = {"orders_truncated": 0, "lead_E4_cv": 0}       # the configuration of V1-V3


# ---- configuration and streams ------------------------------------------------------------------

def test_config_reads_every_assumption_and_levels():
    rows = read_assumptions()
    assert len(rows) == 41
    base = build_config()
    assert base["mu_week"] == 2500 and base["lead_E3"] == 25 and base.truncate and base.e1_backorders
    low = build_config(levels={"ar1_rho": "low"}, values={"safety_z": 2.0})
    assert low["ar1_rho"] == 0.1 and low["safety_z"] == 2.0 and low.provenance["safety_z"] == "value"
    assert build_config(levels={"*": "high"})["lead_E1"] == 10
    with pytest.raises(ValueError):
        build_config(values={"no_such": 1})
    with pytest.raises(ValueError):
        build_config(levels={"ar1_rho": "middle"})


def test_streams_are_reproducible_and_separate():
    a = rng.stream(7, "demand").random(5)
    assert np.array_equal(a, rng.stream(7, "demand").random(5))
    assert not np.array_equal(a, rng.stream(7, "factors").random(5))
    assert not np.array_equal(a, rng.stream(8, "demand").random(5))
    assert not np.array_equal(a, np.random.default_rng(7).random(5))      # apart from plain seeds
    arr, out = rng.task_streams(7, 3)
    assert len(arr) == len(out) == 3
    assert not np.array_equal(arr[0].random(3), out[0].random(3))


# ---- formulas ------------------------------------------------------------------------------------

def test_forecast_error_sd_small_cases():
    s, r = 500.0, 0.5
    assert forecast_error_sd(r, s, 0, 1) == pytest.approx(s)
    assert forecast_error_sd(r, s, 1, 1) == pytest.approx(s * np.sqrt(1 + r * r))       # eps2 + r eps1
    assert forecast_error_sd(r, s, 0, 2) == pytest.approx(s * np.sqrt((1 + r) ** 2 + 1))
    assert forecast_error_sd(0.0, s, 3, 4) == pytest.approx(s * 2.0)                    # i.i.d.: sqrt(4)


def test_forecast_error_sd_by_simulation():
    g = np.random.default_rng(3)
    r, s, off, n = 0.6, 1.0, 2, 3
    eps = g.standard_normal((200_000, off + n))
    dev = np.zeros(200_000)
    total = np.zeros(200_000)
    for j in range(off + n):
        dev = r * dev + eps[:, j]
        if j >= off:
            total += dev
    assert total.std() == pytest.approx(forecast_error_sd(r, s, off, n), rel=0.01)


def test_core_variance_identity():
    """Q = D + c (D_t - D_{t-1}) with c = rho (1 - rho^Lam) / (1 - rho) has the Holland & Sodhi variance."""
    for r in (0.1, 0.5, 0.9):
        for lam in (0, 1, 2, 5, 11):
            c = r * (1 - r ** lam) / (1 - r)
            direct = ((1 + c) ** 2 + c * c - 2 * (1 + c) * c * r) / (1 - r * r)
            assert core_order_variance(r, 1.0, lam) == pytest.approx(direct)
        assert core_order_variance(r, 1.0, 0) == pytest.approx(1 / (1 - r * r))          # Var(D)


def test_protection_offsets_and_safety_stock():
    cfg = build_config()
    assert list(protection_weeks(cfg)) == [2, 3, 6]
    assert list(offsets(protection_weeks(cfg))) == [0, 2, 5]
    s = safety_stocks(cfg)
    sig = 0.2 * 2500
    assert s[E1] == pytest.approx(1.65 * forecast_error_sd(0.5, sig, 0, 2))
    assert s[E3] == pytest.approx(1.65 * np.hypot(forecast_error_sd(0.5, sig, 5, 6), 2500 * 0.2 * 5))
    assert safety_stocks(build_config(values={"lead_E4_cv": 0}))[E3] == pytest.approx(
        1.65 * forecast_error_sd(0.5, sig, 5, 6))
    with pytest.raises(ValueError):
        protection_weeks(build_config(values={"lead_E1": 7}))


# ---- timing and accounting -----------------------------------------------------------------------

@pytest.mark.parametrize("leads", [(5, 10, 25), (10, 20, 45), (5, 5, 20)])
def test_steady_state_under_constant_demand(leads):
    """Constant demand mu: every order is mu and every echelon ends each week at its safety stock.

    This pins the timing: an item dispatched on day d arrives at the start of day d + l + 1, and the
    protection period is the lead time plus the review week.
    """
    cfg = build_config(values={"lead_E1": leads[0], "lead_E2": leads[1], "lead_E3": leads[2],
                               "lead_E4_cv": 0, "demand_cv": 0})
    weeks = 60
    D = np.full((weeks, 4), 2500.0)
    res = run_chain(cfg, weeks, demand=D, check_every=1)
    ch = res["chain"]
    assert np.allclose(res["orders"], 2500.0)
    assert np.allclose(res["served"], D)
    assert np.allclose(ch.on_hand, ch.s[:, None])
    assert not ch.backlog_e1.any() and not ch.due.any()


@pytest.mark.parametrize("backorders", [1, 0])
def test_position_invariant_in_the_base_case(backorders):
    """Truncated orders, stochastic E4 lead times, backorders or lost sales: the accounting identity
    of the inventory position equals the position recomputed from the physical state every day."""
    cfg = build_config(values={"e1_backorders": backorders, "safety_z": 0.5, "demand_cv": 0.3})
    res = run_chain(cfg, 400, rng.stream(11, "demand"), rng_e4=rng.stream(11, "e4_lead"), check_every=1)
    ch = res["chain"]
    assert ch.trunc_binds.sum() > 0                      # truncation is exercised
    assert (ch.on_hand >= -1e-9).all()
    if backorders:
        assert not res["lost"].any()
    else:
        assert res["lost"].sum() > 0 and not ch.backlog_e1.any()


def test_delay_ledgers_move_only_the_named_units():
    cfg = build_config(values={"lead_E4_cv": 0, "demand_cv": 0})
    weeks = 30
    D = np.full((weeks, 4), 2500.0)
    ch = Chain(cfg, weeks * 5)
    ch.initialise()
    ch.dispatch_delay[E1][2].append([1000.0, 3])           # the next 1000 units of family 2 to E1, 3 days late
    ch.arrival_delay[E3][0].append([500.0, 4])             # the next 500 units of family 0 arriving at E3
    for w in range(weeks):
        for d in range(5):
            t = w * 5 + d
            ch.arrivals(t)
            ch.settle(t)
            ch.serve(D[w] / 5)
            if d == 4:
                ch.review(D[w], t)
            assert np.allclose(ch.positions_from_parts(t + 1), ch.ip)
    assert not ch.dispatch_delay[E1][2] and not ch.arrival_delay[E3][0]


# ---- V1 to V3 ------------------------------------------------------------------------------------

def omega2(orders: np.ndarray, received: np.ndarray) -> np.ndarray:
    """CV of weekly orders over CV of weekly demand received, per family (T = one week)."""
    cv = lambda x: x.std(axis=0) / x.mean(axis=0)            # noqa: E731
    return cv(orders) / cv(received)


def test_V1_orders_equal_demand_under_iid_demand():
    cfg = build_config(values={**ANALYTIC, "ar1_rho": 0.0})
    res = run_chain(cfg, 2000, rng.stream(1, "demand"))
    D, Q = res["demand"][52:], res["orders"][52:]
    received = [D, Q[:, E1], Q[:, E2]]
    for k in (E1, E2, E3):
        w2 = omega2(Q[:, k], received[k])
        assert np.all(np.abs(w2 - 1) <= 0.02), (k, w2)
        assert np.allclose(Q[:, k], D, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("values", [
    {"ar1_rho": 0.5, "demand_cv": 0.2},                                              # base
    {"ar1_rho": 0.9, "demand_cv": 0.1, "lead_E1": 10, "lead_E2": 20, "lead_E3": 45},   # high rho, long leads
    {"ar1_rho": 0.1, "demand_cv": 0.2, "lead_E1": 5, "lead_E2": 5, "lead_E3": 20},     # low rho, short leads
])
def test_V2_core_variance_of_every_echelon(values):
    cfg = build_config(values={**ANALYTIC, "safety_z": 4.0, **values})
    weeks, warm = 20_000, 100
    res = run_chain(cfg, weeks, rng.stream(2, "demand"))
    Q = res["orders"][warm:]
    lam = np.cumsum(protection_weeks(cfg))
    sigma = cfg["demand_cv"] * cfg["mu_week"]
    for k in (E1, E2, E3):
        sim = Q[:, k].var(axis=0, ddof=1).mean()
        core = core_order_variance(cfg["ar1_rho"], sigma, int(lam[k]))
        assert sim == pytest.approx(core, rel=0.05), (k, sim, core)


def test_V3_order_deviations_at_E2():
    """Deviations h ~ N(0, E^2) i.i.d. added to E2's orders, five levels of E sharing one demand path.

    ADR 0021 criteria: E2's variance increase is linear in E^2 (R^2 >= 0.95); E1's change is within its
    95% CI of 0; E3's change is positive. The order-up-to rule corrects a deviation the next week, so
    each increase is 2 E^2 (Q'' = Q + h_t - h_{t-1}); this is also checked, within 5%. Holland & Sodhi
    (2004, p. 257, Table 1) report slopes of 1.87 (the node with the deviation) and 1.80 (upstream).
    """
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    weeks, warm, F0 = 40_000, 100, 4
    cfg = build_config(values={**ANALYTIC, "safety_z": 4.0, "families": F0 * len(levels)})
    sigma = cfg["demand_cv"] * cfg["mu_week"]
    E = levels * sigma
    D0 = demand_path(rng.stream(3, "demand"), weeks, F0, cfg["mu_week"], cfg["ar1_rho"], cfg["demand_cv"])
    z = rng.stream(3, "events").standard_normal((weeks, F0))
    dev = np.zeros((weeks, 3, F0 * len(levels)))
    for b, e in enumerate(E):
        dev[:, E2, b * F0:(b + 1) * F0] = e * z
    res = run_chain(cfg, weeks, demand=np.tile(D0, len(levels)), deviations=dev)
    Q = res["orders"][warm:]
    var = np.array([[Q[:, k, b * F0:(b + 1) * F0].var(axis=0, ddof=1).mean() for b in range(len(levels))]
                    for k in range(3)])
    dV = var - var[:, :1]
    x = E ** 2
    slope, icpt = np.polyfit(x, dV[E2], 1)
    r2 = 1 - ((dV[E2] - (slope * x + icpt)) ** 2).sum() / ((dV[E2] - dV[E2].mean()) ** 2).sum()
    assert r2 >= 0.95
    assert slope == pytest.approx(2.0, rel=0.05)
    # E1: the same orders in every block (common demand), so its change is 0 and inside any CI of 0
    for b in range(1, len(levels)):
        assert np.allclose(Q[:, E1, b * F0:(b + 1) * F0], Q[:, E1, :F0])
    assert np.all(np.abs(dV[E1]) <= 1e-6 * var[E1, 0])
    assert np.all(dV[E3][1:] > 0)
    assert np.polyfit(x, dV[E3], 1)[0] == pytest.approx(2.0, rel=0.05)
