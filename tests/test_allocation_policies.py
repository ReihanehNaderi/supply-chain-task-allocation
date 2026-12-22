"""Stage 7: the policies of the model of article Section 3 and online supplement S1 on synthetic placeholder instances (ADR 0020, decision 7)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from allocation_helpers import synthetic
from allocation import M0, M1, M3, M4, NM, milp, policies
from allocation.core import cvar, delta
from allocation.evaluate import evaluate, own_loss, state_loads
from allocation.scenarios import planning


@pytest.mark.parametrize("seed", range(10))
def test_p8_is_never_beaten_on_its_planning_set(seed):
    """P8 is optimal on the planning set, so every feasible plan must cost at least as much there.

    A violation would expose an over-constrained 'optimum'."""
    inst = synthetic(8, 300 + seed, scarcity=0.35 + 0.08 * seed)
    q, s_seed = 150, 77 + seed
    plan = planning(inst, q=q, seed=s_seed)
    pols = policies.all_policies(inst, plan, q=q, seed=s_seed, gap=1e-9)
    if pols["P8"]["status"] != 0:
        pytest.skip("no feasible plan")
    best = evaluate(inst, plan, pols["P8"]["modes"])["objective"]
    for name, res in pols.items():
        if res.get("modes") is None:
            continue
        ev = evaluate(inst, plan, res["modes"])
        if ev["over_capacity"] == 0 and ev["infeasible_modes"] == 0:
            assert ev["objective"] >= best * (1 - 1e-7), name


def test_plans_over_capacity_are_flagged_not_repaired():
    inst = synthetic(10, 1, scarcity=0.3)
    plan = planning(inst, q=50)
    p1 = policies.p1(inst)["modes"]
    assert np.all(p1 == M0)
    assert evaluate(inst, plan, p1)["over_capacity"] > 0


def test_p5_tiers_in_rank_thirds():
    inst = synthetic(35, 3)
    res = policies.p5(inst)
    sizes = [len(res["tiers"][k]) for k in ("high", "medium", "low")]
    assert sizes == [12, 12, 11]
    assert set(res["modes"][res["tiers"]["high"]]) <= {M0, M3}
    assert M4 not in set(res["modes"][res["tiers"]["medium"]])
    rr = policies.p5(inst, rule_first=True)["modes"]
    rules = inst.feasible[:, M1] & (inst.phi >= policies.PHI_BAR)
    assert np.all(rr[rules] == M1)


@pytest.mark.parametrize("seed", range(6))
def test_p6_returns_an_equilibrium(seed):
    inst = synthetic(7, 40 + seed, scarcity=0.6)
    plan = planning(inst, q=100, seed=seed)
    res = policies.p6(inst, plan)
    assert res["converged"]
    modes = res["modes"]
    if state_loads(inst, plan, modes)[0] > inst.rho_max:
        pytest.skip("even the least-load plan exceeds the pool")
    for i in range(inst.n):
        loads = state_loads(inst, plan, modes)
        own = own_loss(inst, plan, i, modes[i], delta(loads, inst.rv))
        cur = inst.K[i, modes[i]] + plan.weights @ own + inst.lam * cvar(own, inst.alpha, plan.weights)
        for m in np.flatnonzero(inst.feasible[i]):
            trial = modes.copy()
            trial[i] = m
            lt = state_loads(inst, plan, trial)
            if lt[0] > inst.rho_max + 1e-12:
                continue
            o = own_loss(inst, plan, i, m, delta(lt, inst.rv))
            v = inst.K[i, m] + plan.weights @ o + inst.lam * cvar(o, inst.alpha, plan.weights)
            assert v >= cur - 1e-6


def test_p_mahala_meets_its_constraints():
    for seed in range(8):
        inst = synthetic(8, 90 + seed, scarcity=0.9)
        res = policies.p_mahala(inst)
        if res["status"] != 0:
            continue
        modes = res["modes"]
        e = policies.nominal_errors(inst)[np.arange(inst.n), modes]
        assert np.sum(inst.V * (1 - e)) >= np.sum(inst.V * (1 - inst.eH)) - 1e-6
        assert np.sum(inst.V * inst.hours[np.arange(inst.n), modes]) <= inst.rho_max * inst.H + 1e-6
        assert np.all(res["allowed"][np.arange(inst.n), modes])


def test_blind_variants_equal_p8_when_there_is_nothing_to_be_blind_to():
    inst = synthetic(6, 5, scarcity=0.7)
    inst = replace(inst, P=np.zeros((6, 6)), var_D=0.0, var_S=0.0, rho_D=0.0, rho_S=0.0)
    plan = planning(inst, q=80, seed=3)
    p8 = policies.p8(inst, plan, gap=1e-9)
    assert policies.p7p(inst, 80, 3, gap=1e-9)["objective"] == pytest.approx(p8["objective"], rel=1e-7)
    assert policies.p8c(inst, 80, 3, gap=1e-9)["objective"] == pytest.approx(p8["objective"], rel=1e-7)


def test_p7d_plans_at_nominal_review_quality():
    inst = synthetic(6, 8, scarcity=0.6)
    plan = planning(inst, q=80, seed=1)
    res = policies.p7d(inst, plan, gap=1e-9)
    assert res["status"] == 0
    d0 = float(delta(0.0, inst.rv))
    direct = milp.solve(inst, plan, fixed_delta=d0, gap=1e-9)
    assert res["objective"] == pytest.approx(direct["objective"], rel=1e-9)
    assert NM == 6
