"""Stage 7: scenario v as an exact MILP over episode months and segments (the model of article Section 3 and online supplement S1)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from allocation_helpers import params_of, raw_of, synthetic
from allocation import M1, M3, MODES, milp
from allocation.data import ARMS, Regime, build_instance
from allocation.evaluate import evaluate
from allocation.regime import affected_errors, episode_months, segments, stale_shares
from allocation.scenarios import draw, planning
from reference import regime_model


def with_regime(inst, rng, taus=(1.0, 1.0, 0.5), p=0.1, chi=0.1, escalation="none", gamma=0.5, eta=0.25):
    n = inst.n
    exposed = np.zeros(n, dtype=bool)
    exposed[rng.choice(n, size=max(1, n // 2), replace=False)] = True
    upd = rng.uniform(0.0, 0.05, n)
    reg = Regime(family="company", exposed=exposed, chi=chi, nu=p * chi, tau_rules=taus[0], tau_AI=taus[1],
                 tau_0=taus[2], gamma=gamma, eta=eta, step_stale=np.ones(n), step_upd=upd, agent_stale=np.ones(n),
                 agent_upd=upd.copy(), escalation=escalation, q_s=40)
    return replace(inst, regime=reg)


def par_raw(inst, s):
    par = params_of(inst)
    reg = inst.regime
    par.update(exposed=list(map(bool, reg.exposed)), chi=reg.chi, nu=reg.nu, tau_rules=reg.tau_rules,
               tau_AI=reg.tau_AI, tau_0=reg.tau_0, gamma=reg.gamma, eta=reg.eta,
               step_stale=list(map(float, reg.step_stale)), step_upd=list(map(float, reg.step_upd)),
               agent_stale=list(map(float, reg.agent_stale)), agent_upd=list(map(float, reg.agent_upd)),
               escalation=reg.escalation)
    raw = raw_of(s)
    raw["state"] = list(map(int, s.state))
    return par, raw


def test_segments_and_episode_months():
    reg = Regime(family="company", exposed=np.ones(1, dtype=bool), chi=0.1, nu=0.01, tau_rules=1.0, tau_AI=3.0,
                 tau_0=0.5, gamma=0.5, eta=0.25, step_stale=np.ones(1), step_upd=np.zeros(1), agent_stale=np.ones(1),
                 agent_upd=np.zeros(1))
    assert reg.months == 3
    s1 = stale_shares(reg, 1)
    assert s1 == {"rules": 1.0, "ai": 1.0, "people": 0.5}
    assert segments(s1) == [(0.5, True, True, True), (0.5, True, True, False)]
    assert segments(stale_shares(reg, 2)) == [(1.0, False, True, False)]
    assert segments(stale_shares(reg, 3)) == [(1.0, False, True, False)]


def test_stale_ai_and_stale_reviewer_catch_nothing():
    inst = with_regime(synthetic(4, 1), np.random.default_rng(1))
    err, ai, person, *_ = affected_errors(inst, True, True, True)
    assert np.all(ai == 1.0) and np.all(person == 1.0)
    # M3 parts: cx = a = 1, cu = (1 - a) q - a (1 - min(1, m q)) = 0 -> error 1 at every delta
    s = planning(inst, q=30, seed=2)
    mo = episode_months(inst)[0]
    length, a_seg, q_seg = mo.aff_m3[0]
    cu = (1 - a_seg) * q_seg - a_seg * (1 - np.minimum(1, inst.rv.m * q_seg))
    assert np.allclose(cu, 0.0) and np.allclose(a_seg, 1.0)
    assert s.size == 30 + 40


@pytest.mark.parametrize("seed", range(16))
def test_regime_milp_ties_the_independent_reference(seed):
    rng = np.random.default_rng(seed)
    taus = [(1.0, 1.0, 0.5), (1.0, 3.0, 0.5), (2.0, 1.0, 0.25), (0.5, 1.5, 1.0)][seed % 4]
    inst = synthetic(int(rng.integers(3, 5)), 700 + seed, scarcity=float(rng.uniform(0.4, 1.0)),
                     version="derived" if seed % 3 else "global")
    inst = with_regime(inst, rng, taus=taus, p=0.08, escalation="none" if seed % 2 else "roc")
    s = planning(inst, q=60, seed=seed)
    res = milp.solve(inst, s, gap=1e-9)
    par, raw = par_raw(inst, s)
    ref = regime_model.solve(par, raw)
    if ref["modes"] is None:
        assert res["status"] == 2
        return
    assert res["status"] == 0, res["message"]
    assert res["objective"] == pytest.approx(ref["objective"], rel=1e-7)
    assert evaluate(inst, s, res["modes"])["objective"] == pytest.approx(res["objective"], rel=1e-7)


def test_no_event_equals_the_one_state_model():
    inst = synthetic(5, 9, scarcity=0.6)
    reg_inst = with_regime(inst, np.random.default_rng(0), p=0.0)
    a, b = planning(inst, q=80, seed=4), planning(reg_inst, q=80, seed=4)
    assert np.array_equal(a.base, b.base) and np.array_equal(a.m3u, b.m3u) and b.hours.shape[0] == 1
    assert milp.solve(inst, a, gap=1e-9)["objective"] == pytest.approx(milp.solve(reg_inst, b, gap=1e-9)["objective"],
                                                                       rel=1e-9)


def test_more_invalidated_rules_never_make_m1_cheaper():
    inst = synthetic(6, 21, scarcity=0.8)
    prev = None
    for chi in (0.02, 0.05, 0.1, 0.2):
        ri = with_regime(inst, np.random.default_rng(3), chi=chi, p=0.1)
        s = planning(ri, q=200, seed=6)
        ex = ri.regime.exposed & ri.feasible[:, M1]
        cost = ri.K[ex, M1] + s.weights @ s.base[:, ex, M1]
        if prev is not None:
            assert np.all(cost >= prev - 1e-9)
        prev = cost


def test_surge_hours_and_stakes():
    inst = synthetic(6, 22, scarcity=0.8)
    calm = with_regime(inst, np.random.default_rng(3), gamma=0.0, eta=0.0)
    surge = with_regime(inst, np.random.default_rng(3), gamma=0.5, eta=0.25)
    ex = calm.regime.exposed
    hc, hs = episode_months(calm)[0].hours, episode_months(surge)[0].hours
    assert np.allclose(hc[ex, M1], calm.hours[ex, M1])
    assert np.all(hs[ex, M1] >= hc[ex, M1]) and np.allclose(hs[~ex], calm.hours[~ex])
    assert np.all(surge.K >= calm.K - 1e-9)                  # surge hours are paid


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_calibrated_regime_model_is_exact(arm):
    for fam, values in (("classification", {}), ("company", {"nu": 0.005})):
        inst = build_instance(arm, regime={"family": fam, "q_s": 50}, values=values)
        s = planning(inst, q=200, seed=12)
        res = milp.solve(inst, s, gap=1e-9)
        assert res["status"] == 0
        assert evaluate(inst, s, res["modes"])["objective"] == pytest.approx(res["objective"], rel=1e-7)
        assert set(MODES[m] for m in res["modes"]) <= set(MODES)
