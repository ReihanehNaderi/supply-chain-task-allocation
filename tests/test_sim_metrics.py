"""Measures of a run (ADR 0021, decision 11; the simulator specification in online supplement S4), on constructed series with known
values, and on a short synthetic run for the plumbing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sim_helpers import catalogue_instance, mixed_plan  # noqa: E402  (puts src on the path)
from allocation.core import cvar  # noqa: E402
from simulation import metrics  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.run import simulate  # noqa: E402


class Fake(SimpleNamespace):
    def total(self, variant="all", basis="base"):
        return (self.totals if basis == "base" else self.totals_L)[variant]


def test_j_sim_by_hand():
    res = Fake(measured=np.array([False, True, True, True, True]),
               totals={"all": np.array([99.0, 10, 20, 30, 40]), "none": np.array([0.0, 9, 18, 27, 36])})
    # C = 10, 20, 30, 40; Lambda = 1, 2, 3, 4
    assert metrics.j_sim(res, lam=2.0, alpha=0.75)["J"] == pytest.approx(25 + 2 * 4)
    assert metrics.j_sim(res, lam=2.0, alpha=0.5)["J"] == pytest.approx(25 + 2 * 3.5)
    assert metrics.j_sim([res, res], lam=1.0, alpha=0.5)["months"] == 8
    assert metrics.cost_cvar(res, alpha=0.5) == pytest.approx(35.0)


def test_j_sim_under_the_L_basis():
    res = Fake(measured=np.array([False, True, True]),
               totals={"all": np.array([0.0, 10, 20]), "none": np.array([0.0, 9, 18])},
               totals_L={"all": np.array([0.0, 30, 60]), "none": np.array([0.0, 9, 18])})
    # C = 30, 60; Lambda = 21, 42
    out = metrics.j_sim(res, lam=1.0, alpha=0.5, basis="L")
    assert out["mean_cost"] == pytest.approx(45.0) and out["cvar_loss"] == pytest.approx(42.0)
    assert metrics.j_sim(res, lam=1.0, alpha=0.5)["J"] == pytest.approx(15 + 2)
    assert metrics.cost_cvar(res, alpha=0.5, basis="L") == pytest.approx(60.0)


def constructed(weeks=400, F=2, seed=0):
    rng = np.random.default_rng(seed)
    mu = 100.0
    z = rng.standard_normal((weeks, F))
    z -= z[40:].mean(axis=0)                            # centred on the measured weeks (months 10 on)
    d = mu + 10 * z
    o1 = mu + 2 * (d - mu)                              # E1 doubles the swings of demand
    o2 = mu + 3 * (o1 - mu)                             # E2 triples the swings of what it receives
    o3 = o2.copy()                                      # E3 passes them on
    orders = np.stack([o1, o2, o3], axis=1)
    received = np.stack([np.zeros_like(d), o1, o2], axis=1)
    served = 0.9 * d
    trunc = np.zeros((weeks, 3, F), dtype=bool)
    trunc[::4, 2, 0] = True
    chain = SimpleNamespace(orders=orders, received=received, served=served, trunc=trunc)
    months = weeks // 4
    return Fake(demand=d, months=months, measured=np.arange(months) >= 10, chains={"all": chain})


def test_omega_on_constructed_series():
    res = constructed()
    w = metrics.omega(res)
    assert np.allclose(w["omega2"][0], 2.0) and np.allclose(w["omega2"][1], 3.0) and np.allclose(w["omega2"][2], 1.0)
    assert np.allclose(w["omega4"], [2.0, 3.0, 1.0])


def test_fill_rate_and_truncation_share():
    res = constructed()
    assert metrics.fill_rate(res) == pytest.approx(0.9)
    share = metrics.truncation_share(res)
    assert share[2, 0] == pytest.approx(0.25) and share.sum() == pytest.approx(0.25)


def test_measures_on_a_run():
    inst = catalogue_instance(13, scarcity=0.5)
    res = simulate(inst, mixed_plan(inst), build_config(values={"warmup_months": 12}), seed=2, months=15)
    lam = metrics.loss(res)
    C = metrics.total_cost(res)
    assert lam.size == C.size == 3
    j = metrics.j_sim(res, lam=inst.lam, alpha=inst.alpha)
    assert j["J"] == pytest.approx(C.mean() + inst.lam * cvar(lam, inst.alpha))
    u = metrics.utilisation(res)[0]
    p = res.pools[0]
    assert u == pytest.approx(p["arrived"][240:].sum() / p["capacity"][240:].sum())
    d = metrics.delays(res)
    cap = build_config()["overtime_after"] + 1
    ok = ~np.isnan(d["mean"])
    assert ok.any() and np.all((d["mean"][ok] >= 0) & (d["mean"][ok] <= cap))
    assert np.all((d["p95"][ok] >= 0) & (d["p95"][ok] <= cap)) and np.array_equal(d["p95"][ok], np.rint(d["p95"][ok]))
    rq = metrics.review_quality(res)
    assert 0 < rq["normal"]["delta"] <= 1 and np.isnan(rq["episode"]["delta"])
    ev = metrics.event_stats(res)
    assert ev["cost"].sum() == pytest.approx(res.chains["all"].event_cost[res.measured].sum())
    assert ev["cost_origin"].sum() == pytest.approx(ev["cost"].sum())
    hb = metrics.error_bullwhip(res)
    assert hb["omega2"].shape == (3, 4)
