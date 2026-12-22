"""Stage 7: the formal results checked numerically on the production code (the proofs in online supplement S1).

Each check builds the stylised setting in which the result is proven and solves it with src/allocation
(the MILP for the optimum, P6 for the equilibrium). Instances are placeholders, not calibration.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from allocation_helpers import synthetic
from allocation import M0, M1, M2A, M2B, M3, M4, NM, milp, policies
from allocation.core import Reviewer, cvar, delta, roc_catch
from allocation.data import Instance
from allocation.evaluate import evaluate, own_loss, state_loads
from allocation.scenarios import ScenarioSet, draw, planning


def approval_setting(n, rng, equal_loads=True, s=None, spare=False) -> Instance:
    """Section 2.1: each task either M3 or the AI alone (M4 with pi = 1, mu = 0, same costs)."""
    V = rng.integers(50, 500, n)
    ell = rng.uniform(0.12, 0.25) if equal_loads else None
    loads = np.full(n, ell) if equal_loads else rng.uniform(0.05, 0.35, n)
    if spare:
        loads = loads / (2.0 * loads.sum())
    h0 = np.ones(n)
    s_pool = 1.0 / float(np.sum(V * h0))            # H = 1
    hR = loads / V                                   # V_i hR_i / H = load share
    e = rng.uniform(0.0, 0.4, n)
    q = rng.uniform(0.005, 0.12, n)
    rv = Reviewer(version="derived", beta0=float(rng.uniform(0, 0.6)),
                  s=float(rng.uniform(0.5, 2.0)) if s is None else s, beta_max=0.95,
                  rho0=float(rng.uniform(0.2, 0.6)), m=float(rng.uniform(1.0, 4.0)))
    L = rng.uniform(50, 500, n)
    c = e * (1 - np.minimum(1, rv.m * q)) - (1 - e) * q
    d0 = 1 - rv.beta0
    w = float(np.median(np.maximum(c, 1e-6) * d0 * V * L) / np.mean(loads)) * float(rng.uniform(0.5, 1.5))
    feas = np.zeros((n, NM), dtype=bool)
    feas[:, [M3, M4]] = True
    z = np.zeros(n)
    return Instance(arm="stylised", task_ids=[f"S{i}" for i in range(n)], decision_type=["x"] * n,
                    archetype=["x"] * n, V=V, L=L, P=np.zeros((n, n)), phi=z.copy(), eH=q, h0=h0, hR=hR, mu=z.copy(),
                    eAI=e, A=np.full(n, 0.5), cAI=z.copy(), pi=np.ones(n), eA=e.copy(), kappa=np.ones(n), eR=z.copy(),
                    cR=z.copy(), F=np.zeros((n, NM)), feasible=feas, w=w, s_pool=s_pool, rho_max=1.0, f_a=0.05,
                    f_b=0.2, var_D=0.0, var_S=0.0, lam=0.0, alpha=0.95, rv=rv, step_model=["M"] * n,
                    agent_model=["M"] * n)


def expected_set(inst) -> ScenarioSet:
    """One scenario with the expected losses (the setting of §2 is deterministic)."""
    n = inst.n
    VL = inst.V * inst.Lt
    base = np.zeros((1, n, NM))
    base[0, :, M4] = VL * inst.eA
    base[0, :, M0] = VL * inst.eH
    e, q = inst.eAI, inst.eH
    m3x = (VL * e)[None, :]
    m3u = (VL * ((1 - e) * q - e * (1 - np.minimum(1, inst.rv.m * q))))[None, :]
    return ScenarioSet(weights=np.ones(1), state=np.zeros(1, dtype=int), hours=inst.hours[None], upper=np.array([1.0]),
                       base=base, m3x=m3x, m3u=m3u, seed=0, kind="expected")


def c_of(inst):
    e, q = inst.eAI, inst.eH
    return e * (1 - np.minimum(1, inst.rv.m * q)) - (1 - e) * q


@pytest.mark.parametrize("seed", range(60))
def test_p_i_a_prime_equal_loads(seed):
    """Theorem P-i (A'): the optimum loads the pool no more than the equilibrium, and is nested in the
    top-k_e set by V c L~; tasks with c < 0 are never approved (Lemma 1')."""
    rng = np.random.default_rng(seed)
    inst = approval_setting(int(rng.integers(6, 11)), rng)
    s = expected_set(inst)
    opt = milp.solve(inst, s, gap=1e-9)
    eq = policies.p6(inst, s)
    assert opt["status"] == 0 and eq["converged"]
    rho_opt = state_loads(inst, s, opt["modes"])[0]
    rho_eq = state_loads(inst, s, eq["modes"])[0]
    assert rho_opt <= rho_eq + 1e-12
    S_opt = set(np.flatnonzero(opt["modes"] == M3))
    S_eq = set(np.flatnonzero(eq["modes"] == M3))
    order = np.argsort(-(inst.V * c_of(inst) * inst.Lt), kind="stable")
    assert S_opt <= set(order[:len(S_eq)])
    neg = set(np.flatnonzero(c_of(inst) < 0))
    assert not (neg & S_opt) and not (neg & S_eq)


@pytest.mark.parametrize("seed", range(30))
def test_p_i_constant_dilution_with_spare_capacity(seed):
    """(A') item 5: with delta constant and spare capacity, the equilibrium is optimal."""
    rng = np.random.default_rng(1000 + seed)
    inst = approval_setting(int(rng.integers(6, 11)), rng, s=0.0, spare=True)
    s = expected_set(inst)
    opt = milp.solve(inst, s, gap=1e-9)
    eq = policies.p6(inst, s)
    assert evaluate(inst, s, eq["modes"])["objective"] == pytest.approx(opt["objective"], rel=1e-7)


def _equilibria(inst, s):
    n = inst.n
    out = []
    for subset in itertools.product([M4, M3], repeat=n):
        modes = np.array(subset)
        loads = state_loads(inst, s, modes)
        if loads[0] > inst.rho_max + 1e-12:
            continue
        stable = True
        for i in range(n):
            cur = inst.K[i, modes[i]] + own_loss(inst, s, i, modes[i], delta(loads, inst.rv))[0]
            alt = M4 if modes[i] == M3 else M3
            trial = modes.copy()
            trial[i] = alt
            lt = state_loads(inst, s, trial)
            if lt[0] > inst.rho_max + 1e-12:
                continue
            if inst.K[i, alt] + own_loss(inst, s, i, alt, delta(lt, inst.rv))[0] < cur - 1e-9:
                stable = False
                break
        if stable:
            out.append(loads[0])
    return out


@pytest.mark.parametrize("seed", range(40))
def test_p_i_conjecture_c_unequal_loads(seed):
    """Conjecture P-i (C): the optimum's load does not exceed the most-loaded equilibrium's."""
    rng = np.random.default_rng(2000 + seed)
    inst = approval_setting(int(rng.integers(5, 9)), rng, equal_loads=False)
    s = expected_set(inst)
    eqs = _equilibria(inst, s)
    assert eqs, "an equilibrium existed in every checked instance (online supplement S1)"
    opt = milp.solve(inst, s, gap=1e-9)
    assert state_loads(inst, s, opt["modes"])[0] <= max(eqs) + 1e-12


@pytest.mark.parametrize("p, ell", [(0.3, 0.2), (0.6, 0.15), (0.9, 0.25)])
def test_p_iv_serial_chain_upstream_first(p, ell):
    """Corollary P-iv (3): in a serial chain of identical tasks, the most upstream tasks are approved."""
    rng = np.random.default_rng(7)
    n = 6
    inst = approval_setting(n, rng)
    P = np.zeros((n, n))
    for i in range(n - 1):
        P[i, i + 1] = p
    rv = Reviewer(version="derived", beta0=0.3, s=1.5, beta_max=0.95, rho0=0.3, m=1.5)
    V = np.full(n, 200)
    inst = replace(inst, V=V, L=np.full(n, 100.0), P=P, eAI=np.full(n, 0.2), eA=np.full(n, 0.2),
                   eH=np.full(n, 0.02), hR=np.full(n, ell) / V, s_pool=1.0 / float(np.sum(V)), w=100.0 * 200 * 0.1,
                   rv=rv)
    s = expected_set(inst)
    opt = milp.solve(inst, s, gap=1e-9)
    approved = np.flatnonzero(opt["modes"] == M3)
    assert list(approved) == list(range(len(approved)))


def test_p_iii_m3_exposure_is_affine_in_the_factor():
    """§2.6: at a fixed load, M3's error is o + a (1 - r - o), slope b/e = 1 - delta (1 - (m - 1) q)."""
    inst = synthetic(5, 11, scarcity=5.0, var_D=0.3, var_S=0.0, family="gamma")   # the affine setting of §4.1
    inst.V[:] = 10**8
    s = draw(inst, 400, 5)
    d = float(delta(0.0, inst.rv))
    for i in range(inst.n):
        y = (s.m3x[:, i] + s.m3u[:, i] * d) / (inst.V[i] * inst.Lt[i])
        x = s.raw["eAIp"][i] * s.raw["ZA"][:, i]
        keep = x < 1.0
        slope, icpt = np.polyfit(x[keep], y[keep], 1)
        q = inst.eH[i]
        assert slope == pytest.approx(1 - d * (1 - (inst.rv.m - 1) * min(q, 1 / inst.rv.m)), abs=2e-3)
        assert icpt == pytest.approx(q * d, abs=2e-4)


def _exposure(inst, i, m):
    e, eH = inst.eAI[i], inst.eH[i]
    if m in (M0, M1):
        return 0.0
    if m in (M2A, M2B):
        f = inst.f_a if m == M2A else inst.f_b
        t = float(roc_catch(inst.A[i], f))
        return e * (1 - t + t * eH - f * eH)
    if m == M3:
        d = float(delta(0.0, inst.rv))
        r, o = (1 - min(1, inst.rv.m * eH)) * d, eH * d
        return e * (1 - r - o)
    return inst.pi[i] * inst.eA[i]


def test_p_iii_monotone_diversification():
    """Theorem P-iii (2): a heavier-tailed common factor moves every task, weakly, to lower exposure."""
    for seed in range(6):
        inst = synthetic(6, 60 + seed, scarcity=50.0, var_S=0.0, family="gamma")
        inst.V[:] = 10**8
        inst.eAI[:] = np.minimum(inst.eAI, 0.05)
        inst.eA[:] = np.minimum(inst.eA, 0.05)
        inst = replace(inst, rv=Reviewer(version="derived", beta0=0.4, s=0.0, beta_max=0.9, rho0=0.5, m=1.5),
                       lam=1.0, alpha=0.95)
        low = draw(replace(inst, var_D=0.0), 1000, 9)
        high = draw(replace(inst, var_D=1.0), 1000, 9)
        assert cvar(high.raw["D"], 0.95) > cvar(low.raw["D"], 0.95) + 0.5
        m_low = milp.solve(inst, low, gap=1e-9)["modes"]
        m_high = milp.solve(inst, high, gap=1e-9)["modes"]
        for i in range(inst.n):
            assert _exposure(inst, i, m_high[i]) <= _exposure(inst, i, m_low[i]) + 1e-12


def test_p_iii_vendor_bound():
    """Theorem P-iii (5): splitting across vendors cannot bring the tail below the shared difficulty."""
    inst = synthetic(2, 3, var_D=0.5, var_S=0.0, family="gamma")
    shared = draw(inst, 20_000, 1, agent_independent=True)
    assert np.allclose(shared.raw["ZA"][:, 0], shared.raw["ZB"][:, 0])     # var_S = 0: the factors coincide
    inst2 = synthetic(2, 3, var_D=0.5, var_S=0.5, family="gamma")
    s = draw(inst2, 20_000, 1, agent_independent=True)
    za, zb, D = s.raw["ZA"][:, 0], s.raw["ZB"][:, 0], s.raw["D"]
    split, single, floor = cvar(0.5 * za + 0.5 * zb, 0.95), cvar(za, 0.95), cvar(D, 0.95)
    assert floor * 0.99 <= split <= single * 1.01
    assert split < single


# ------------------------------------------------------------------ probit family (ADR 0015 amendment 2)
def test_p_iii_separability_under_the_probit_family():
    """Within one model identity every AI error is an increasing function of the same index W, so in the
    large-volume limit the losses are comonotone and CVaR is additive: P8's objective tends to the sum of
    the per-task optima. At finite volume the independent binomial noise diversifies a little, so the
    gap is positive and shrinks like 1/sqrt(V) (measured 2026-11-20: 1.0e-2, 1.1e-3, 1.1e-4 at V = 1e5,
    1e7, 1e9)."""
    gaps = {}
    for V in (10**5, 10**9):
        inst = synthetic(6, 31, scarcity=50.0, rho_D=0.5, rho_S=0.1)
        inst.V[:] = V
        inst = replace(inst, P=np.zeros((6, 6)), rv=Reviewer(version="derived", beta0=0.4, s=0.0, beta_max=0.9,
                                                             rho0=0.5, m=1.5), lam=1.0, alpha=0.95)
        s = draw(inst, 1000, 3)
        opt = milp.solve(inst, s, gap=1e-9)
        d = np.array([float(delta(0.0, inst.rv))])
        total = 0.0
        for i in range(inst.n):
            total += min(inst.K[i, m] + s.weights @ own_loss(inst, s, i, m, d)
                         + inst.lam * cvar(own_loss(inst, s, i, m, d), inst.alpha, s.weights)
                         for m in np.flatnonzero(inst.feasible[i]))
        gaps[V] = (total - opt["objective"]) / total
        assert gaps[V] >= -1e-9                       # CVaR is sub-additive: the portfolio never costs more
    assert gaps[10**9] < 3e-4
    assert gaps[10**9] < gaps[10**5] / 30


def test_p_iii_vendor_bound_under_the_probit_family():
    inst = synthetic(2, 3, rho_D=0.4, rho_S=0.3)
    s = draw(inst, 20_000, 1, agent_independent=True)
    from allocation.scenarios import probit_rate
    e = 0.2
    pa = probit_rate(e, s.raw["WA"][:, 0], s.raw["sd"])
    pb = probit_rate(e, s.raw["WB"][:, 0], s.raw["sd"])
    psi = probit_rate(e, np.sqrt(0.4) * s.raw["XD"], np.sqrt(1 - 0.4))   # E[p | X_D]
    split, single, floor = cvar(0.5 * pa + 0.5 * pb, 0.95), cvar(pa, 0.95), cvar(psi, 0.95)
    assert floor * 0.99 <= split <= single * 1.01
    assert split < single
