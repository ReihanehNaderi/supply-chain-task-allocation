"""Stage 7: formulas, instance data and scenarios of src/allocation (ADR 0020).

Tests assert agreement only; nothing about allocations on calibrated values is printed (decision 9).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from allocation import M0, M1, M2A, M2B, M3, M4, NM  # noqa: E402
from allocation import core, scenarios  # noqa: E402
from allocation.data import ARMS, JEV, build_instance  # noqa: E402
from allocation.evaluate import evaluate, state_loads  # noqa: E402

TASK_TABLE = REPO / "data" / "calibrated_params" / "stage6-task-parameters.csv"
PARAM_TABLE = REPO / "data" / "calibrated_params" / "stage6-parameters.csv"


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


RV = core.Reviewer(version="derived", beta0=0.4, s=0.5, beta_max=0.8, rho0=0.6, m=2.0, r0=0.342, o=0.034)


# ------------------------------------------------------------------------------------------- formulas
def test_mode_errors_hours_costs_by_hand():
    person, rule, ai, agent, phi, pi = 0.03, 0.002, 0.1, 0.08, 0.7, 0.9
    t_a, t_b = 0.4, 0.6
    s_a, s_b = ai * t_a + (1 - ai) * 0.05, ai * t_b + (1 - ai) * 0.2
    e = core.mode_errors(np.array([person]), np.array([rule]), np.array([ai]), np.array([agent]),
                         np.array([t_a]), np.array([s_a]), np.array([t_b]), np.array([s_b]),
                         np.array([phi]), np.array([pi]), np.array([person]), 0.5, RV)[0]
    assert e[M0] == pytest.approx(0.03)
    assert e[M1] == pytest.approx(0.7 * 0.002 + 0.3 * 0.03)
    assert e[M2A] == pytest.approx(0.1 * 0.6 + 0.085 * 0.03)
    assert e[M2B] == pytest.approx(0.1 * 0.4 + (0.06 + 0.18) * 0.03)
    # derived reviewer: r = (1 - m q) d = 0.94 * 0.5, o = q d = 0.015
    assert e[M3] == pytest.approx(0.1 * (1 - 0.47) + 0.9 * 0.015)
    assert e[M4] == pytest.approx(0.9 * 0.08 + 0.1 * 0.03)
    h = core.mode_hours(np.array([2.0]), np.array([0.5]), np.array([phi]), np.array([s_a]), np.array([s_b]),
                        np.array([pi]), np.array([0.1]))[0]
    assert list(h) == pytest.approx([2.0, 0.6, 0.17, 0.48, 0.5, 0.3])
    c = core.mode_opcost(np.array([phi]), np.array([0.05]), np.array([0.01]), np.array([3.0]))[0]
    assert list(c) == pytest.approx([0, 0.035, 0.01, 0.01, 0.01, 0.03])
    K = core.fixed_costs(np.array([[0, 1000, 1500, 1500, 1500, 3000.0]]), np.array([100.0]), c[None, :], 45.0,
                         h[None, :])[0]
    assert K[M1] == pytest.approx(1000 + 100 * (0.035 + 45 * 0.6))


def test_roc_at_auroc_half_gives_f():
    for f in (0.05, 0.2):
        assert core.roc_catch(np.array([0.5, 0.3]), f) == pytest.approx([f, f])  # A below 0.5 is floored


def test_reviewer_limits_and_cap():
    q = np.array([0.01, 0.05, 0.8])
    r, o = core.reviewer_r_o(q, 1.0, RV)            # beta = 0: an independent second opinion
    assert r == pytest.approx([0.98, 0.9, 0.0])     # m q = 1.6 is capped at 1
    assert o == pytest.approx(q)
    r, o = core.reviewer_r_o(q, 1e-12, RV)          # beta -> 1: rubber-stamping
    assert np.all(r < 1e-11) and np.all(o < 1e-11)


def test_global_reviewer_equals_r0_at_normal_load():
    rv1 = core.Reviewer(version="global", beta0=0.483, s=0.2, beta_max=0.8, rho0=0.7, m=1.83, r0=0.342, o=0.034)
    for rho in (0.0, 0.5, 0.7):
        r, o = core.reviewer_r_o(np.array([0.03]), core.delta(rho, rv1), rv1)
        assert r[0] == pytest.approx(0.342) and o[0] == pytest.approx(0.034)
    r, _ = core.reviewer_r_o(np.array([0.03]), core.delta(1.0, rv1), rv1)
    assert r[0] == pytest.approx(0.342 * (1 - (0.483 + 0.2 * 0.3)) / (1 - 0.483))


def test_delta_and_breakpoints():
    assert core.delta(0.5, RV) == pytest.approx(0.6)
    assert core.delta(1.0, RV) == pytest.approx(0.4)
    assert core.delta(2.0, RV) == pytest.approx(0.2)       # capped at beta_max above rho_max
    assert core.breakpoints(RV, 1.0) == pytest.approx([0.0, 0.6, 1.0])
    assert core.breakpoints(RV, 2.0) == pytest.approx([0.0, 0.6, 1.4, 2.0])


def test_weighted_and_equal_cvar_by_hand():
    assert core.cvar([1, 2, 3, 4], 0.8, [0.4, 0.3, 0.2, 0.1]) == pytest.approx(3.5)
    assert core.cvar(np.arange(1, 101), 0.95) == pytest.approx(98.0)


# ------------------------------------------------------------------------------------------- data
@pytest.mark.parametrize("arm", sorted(ARMS))
def test_instance_values_equal_the_tables(arm):
    inst = build_instance(arm)
    t = rows(TASK_TABLE)
    assert inst.n == 35
    names = {"V_i": "V", "L_i": "L", "phi_i": "phi", "q (= eH)": "eH", "h0": "h0", "hR": "hR", "mu": "mu"}
    for r in t:
        i = inst.task_ids.index(r["task_id"])
        if r["param"] in names and r["arm"] == "":
            assert float(getattr(inst, names[r["param"]])[i]) == pytest.approx(float(r["base"])), r
        if r["param"] in ("eAI", "A", "cAI", "pi", "eA", "kappa") and r["arm"] == ARMS[arm]:
            assert float(getattr(inst, r["param"])[i]) == pytest.approx(float(r["base"])), r
    for name in ("eAI", "A", "cAI", "pi", "eA", "kappa"):
        assert np.isfinite(getattr(inst, name)).all()
        assert ARMS[arm] in inst.provenance[name]
    assert inst.feasible[:, M0].all() and inst.feasible[:, M3].all()
    assert not inst.feasible[inst.phi == 0, M1].any()
    assert inst.H == pytest.approx(inst.s_pool * float(np.sum(inst.V * inst.h0)))


def test_levels_and_hash():
    base, low, high = build_instance("opus"), build_instance("opus", levels={"*": "low"}), \
        build_instance("opus", levels={"eAI": "high"})
    t = [r for r in rows(TASK_TABLE) if r["param"] == "eAI" and r["arm"] == ARMS["opus"]]
    for r in t:
        i = base.task_ids.index(r["task_id"])
        assert high.eAI[i] == pytest.approx(float(r["high"]))
        assert low.eAI[i] == pytest.approx(float(r["low"]))
    p = {(r["param"], r["scope"]): r for r in rows(PARAM_TABLE)}
    assert low.rv.beta0 == pytest.approx(float(p[("beta0", "reviewer")]["low"]))
    assert low.F[0, M4] == pytest.approx(float(p[("F_im", "M4")]["low"]))
    assert base.hash() == build_instance("opus").hash()
    assert base.hash() != high.hash()
    assert base.hash() != build_instance("opus", values={"w": 46.0}).hash()


def test_jev_replaces_only_the_ai_step_on_its_tasks():
    plain, jev = build_instance("gemini"), build_instance("gemini", jev=True)
    jev_tasks = {r["task_id"] for r in rows(TASK_TABLE) if r["arm"] == JEV and r["param"] == "eAI"}
    assert len(jev_tasks) == 16
    for i, t in enumerate(plain.task_ids):
        if t in jev_tasks:
            assert jev.step_model[i] == JEV
        else:
            assert jev.step_model[i] == ARMS["gemini"] and jev.eAI[i] == plain.eAI[i]
        assert jev.eA[i] == plain.eA[i] and jev.pi[i] == plain.pi[i] and jev.agent_model[i] == ARMS["gemini"]


def test_effective_loss_by_hand_on_a_chain():
    n = 35
    P = np.zeros((n, n))
    P[0, 1], P[1, 2] = 0.5, 0.2
    L = np.ones(n)
    L[:3] = [10, 20, 30]
    inst = build_instance("opus", values={"P": P, "L": L})
    assert inst.Lt[:3] == pytest.approx([10 + 0.5 * (20 + 0.2 * 30), 20 + 0.2 * 30, 30])
    P[1, 0] = 1.0
    P[0, 1] = 1.0
    with pytest.raises(ValueError):
        _ = build_instance("opus", values={"P": P}).Lt


def test_calibrated_links_are_acyclic():
    inst = build_instance("luna", levels={"P": "high"})
    assert max(abs(np.linalg.eigvals(inst.P))) < 1e-9
    assert np.all(inst.Lt >= inst.L - 1e-12)


# ------------------------------------------------------------------------------------------- scenarios
def test_gamma_factor_mean_and_variance():
    rng = np.random.default_rng(5)
    x = scenarios.gamma_mean1(rng, 0.88, 400_000)
    assert x.mean() == pytest.approx(1.0, abs=0.01)
    assert x.var() == pytest.approx(0.88, rel=0.03)
    assert np.all(scenarios.gamma_mean1(rng, 0.0, 10) == 1.0)


@pytest.mark.parametrize("var_D", [0.88, 1.76])
def test_mean_matched_truncation(var_D):
    ref = scenarios.reference_Z(var_D, 0.1)
    for e in (0.01, 0.29, 0.405, 0.81):
        ep = scenarios.mean_matched(e, ref)
        assert ep >= e
        assert scenarios.truncated_mean(ep, ref) == pytest.approx(e, abs=1e-9)
    assert scenarios.mean_matched(0.3, scenarios.reference_Z(0.0, 0.0)) == 0.3
    assert scenarios.mean_matched(0.0, ref) == 0.0


def test_binomial_shares_unbiased_and_monotone():
    rng = np.random.default_rng(3)
    U = rng.random(200_000)
    for V, p in ((10, 0.02), (3, 0.05), (100, 0.3)):
        assert scenarios._binom_share(U, V, p).mean() == pytest.approx(p, rel=0.03)
    u = rng.random(1000)
    assert np.all(scenarios._binom_share(u, 10, 0.3) >= scenarios._binom_share(u, 10, 0.1))


def test_scenario_means_match_the_calibrated_errors():
    inst = build_instance("luna", levels={"var_D": "high"})
    es = scenarios.evaluation(inst, q=10_000)
    VLt = inst.V * inst.Lt
    # manual share (M0) and the realised AI error share (from m3x of the derived reviewer)
    m0 = es.weights @ (es.base[:, :, M0] / VLt)
    a = es.weights @ (es.m3x / VLt)
    sd0 = np.sqrt(inst.eH * (1 - inst.eH) / inst.V) / np.sqrt(es.size)
    sdA = np.sqrt(inst.eAI ** 2 * 3.0 + inst.eAI / inst.V) / np.sqrt(es.size)
    assert np.all(np.abs(m0 - inst.eH) <= 5 * sd0 + 1e-12)
    assert np.all(np.abs(a - inst.eAI) <= 5 * sdA + 1e-12)


def test_same_seed_same_draws_and_weights():
    inst = build_instance("gemini")
    a, b, c = scenarios.planning(inst, q=200, seed=7), scenarios.planning(inst, q=200, seed=7), \
        scenarios.planning(inst, q=200, seed=8)
    assert np.array_equal(a.base, b.base) and np.array_equal(a.m3u, b.m3u)
    assert not np.array_equal(a.base, c.base)
    assert a.weights.sum() == pytest.approx(1.0)
    assert np.all(a.base[:, :, M3] == 0)


def test_independent_planning_scenarios_have_no_factor_dispersion():
    inst = build_instance("opus", values={"V": 10_000_000})
    s = scenarios.planning(inst, q=300, seed=4, independent=True)
    a = s.m3x / (inst.V * inst.Lt)
    assert np.allclose(a, inst.eAI, atol=2e-3)


# ------------------------------------------------------------------------------------------- evaluator
def test_evaluator_matches_a_direct_recomputation():
    inst = build_instance("opus")
    s = scenarios.planning(inst, q=300, seed=11)
    rng = np.random.default_rng(0)
    for _ in range(5):
        modes = np.array([rng.choice(np.flatnonzero(inst.feasible[i])) for i in range(inst.n)])
        ev = evaluate(inst, s, modes)
        rho = sum(inst.V[i] * inst.hours[i, modes[i]] for i in range(inst.n)) / inst.H
        d = float(core.delta(rho, inst.rv))
        loss = np.zeros(s.size)
        for i in range(inst.n):
            loss += s.m3x[:, i] + s.m3u[:, i] * d if modes[i] == M3 else s.base[:, i, modes[i]]
        K = sum(inst.K[i, modes[i]] for i in range(inst.n))
        obj = K + float(np.mean(loss)) + inst.lam * core.cvar(loss, inst.alpha)
        assert ev["objective"] == pytest.approx(obj, rel=1e-12)
        assert ev["rho"][0] == pytest.approx(rho)
    all_manual = evaluate(inst, s, np.zeros(inst.n, dtype=int))
    assert all_manual["over_capacity"] > 0          # flagged, never repaired
    assert state_loads(inst, s, np.zeros(inst.n, dtype=int))[0] == pytest.approx(1 / inst.s_pool)


def test_regime_episode_months():
    base = build_instance("opus", regime={"family": "classification"})
    assert base.regime.months == 1 and base.regime.exposed.sum() == 2
    slow = build_instance("opus", regime={"family": "company"}, values={"nu": 0.005, "tau_AI": 3.0})
    assert slow.regime.months == 3 and slow.regime.exposed.sum() == 6
    s = scenarios.planning(slow, q=100)
    assert s.hours.shape[0] == 4 and s.weights.sum() == pytest.approx(1.0)
    assert s.weights[s.state == 0].sum() == pytest.approx(1 - 3 * slow.regime.p)
    with pytest.raises(ValueError):
        build_instance("opus", regime={"family": "company"})   # no measured nu for company rules


# ------------------------------------------------------------------ probit family (ADR 0015 amendment 2)
def test_probit_rates_are_bounded_with_exact_means():
    rng = np.random.default_rng(8)
    X = rng.standard_normal(400_000)
    for e in (0.0, 0.01, 0.3, 0.81, 1.0):
        for rho in (0.0, 0.3, 0.9):
            p = scenarios.probit_rate(e, np.sqrt(rho) * X, np.sqrt(1 - rho))
            assert np.all((p >= 0) & (p <= 1))
            assert p.mean() == pytest.approx(e, abs=2e-3)
    assert np.all(scenarios.probit_rate(0.3, 0.0 * X, 1.0) == pytest.approx(0.3))


def test_probit_is_the_default_and_gamma_the_sensitivity():
    inst = build_instance("opus")
    assert inst.family == "probit" and 0 < inst.rho_D < 1 and 0 <= inst.rho_S < 1
    p = {(r["param"], r["scope"]): r for r in rows(PARAM_TABLE)}
    assert inst.rho_D == pytest.approx(float(p[("rho_D", "shared difficulty")]["base"]))
    assert inst.rho_S == pytest.approx(float(p[("rho_S", "model factor")]["base"]))
    s = scenarios.planning(inst, q=50)
    assert s.raw["family"] == "probit" and s.diag["e_ratio_max"] == 1.0
    g = scenarios.planning(build_instance("opus", family="gamma"), q=50)
    assert g.raw["family"] == "gamma"
    with pytest.raises(ValueError):
        build_instance("opus", family="beta")
