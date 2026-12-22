"""Allocation side of the policies of the model of article Section 3 and online supplement S1 (ADR 0020, decision 7).

Each policy returns an assignment (one mode index per task) and its own status. Policies are planned on
a planning scenario set and compared on an independent evaluation set; the evaluator flags plans over
capacity and never repairs them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp as _milp
from scipy.sparse import coo_matrix

from . import M0, M1, M2A, M2B, M3, M4, NM
from . import milp
from .core import cvar, delta, mode_errors
from .evaluate import own_loss, state_loads
from .scenarios import planning

PHI_BAR = 0.60   # P5-r: the base of the medium coverage tier (ADR 0020, decision 7)


def nominal_errors(inst) -> np.ndarray:
    """Expected error per case of every mode at nominal review quality delta(0), shape (n, 6)."""
    t_a, s_a, t_b, s_b = inst.roc
    d0 = float(delta(0.0, inst.rv))
    return mode_errors(inst.eH, inst.eR, inst.eAI, inst.eA, t_a, s_a, t_b, s_b, inst.phi, inst.pi, inst.eH, d0,
                       inst.rv)


def least_load(inst) -> np.ndarray:
    hrs = np.where(inst.feasible, inst.V[:, None] * inst.hours, np.inf)
    return np.argmin(hrs, axis=1)


def _fill(inst, preferred: int, fallback=None) -> np.ndarray:
    modes = np.full(inst.n, preferred)
    bad = ~inst.feasible[np.arange(inst.n), modes]
    if fallback is None:
        modes[bad] = M0
    else:
        modes[bad] = fallback[bad]
    return modes


def p1(inst):
    return dict(modes=np.full(inst.n, M0))


def p2(inst):
    return dict(modes=_fill(inst, M1))


def p3(inst):
    return dict(modes=_fill(inst, M4, least_load(inst)))


def p4(inst):
    return dict(modes=_fill(inst, M3))


def p5(inst, rule_first: bool = False, phi_bar: float = PHI_BAR):
    """Practitioner risk tiers (Nadkarni 2026): tiers by V L~ e^AI in rank thirds; cheapest allowed mode."""
    score = inst.V * inst.Lt * inst.eAI
    order = sorted(range(inst.n), key=lambda i: (-score[i], inst.task_ids[i]))
    high, medium, low = np.array_split(np.array(order), 3)
    allowed = np.ones((inst.n, NM), dtype=bool)
    allowed[high] = False
    allowed[np.ix_(high, [M0, M3])] = True
    allowed[medium, M4] = False
    allowed &= inst.feasible
    cost = inst.K + (inst.V * inst.Lt)[:, None] * nominal_errors(inst)
    modes = np.argmin(np.where(allowed, cost, np.inf), axis=1)
    if rule_first:
        rules = inst.feasible[:, M1] & (inst.phi >= phi_bar)
        modes[rules] = M1
    return dict(modes=modes, tiers=dict(high=high, medium=medium, low=low))


def _own_value(inst, sset, i, m, d_states, lam, alpha):
    own = own_loss(inst, sset, i, m, d_states)
    return inst.K[i, m] + float(sset.weights @ own) + lam * cvar(own, alpha, sset.weights)


def p6(inst, sset, lam=None, alpha=None, sweeps: int = 200, start=None):
    """Task-by-task equilibrium (ADR 0015 decision 5): round-robin best responses from the least-load modes."""
    lam = inst.lam if lam is None else lam
    alpha = inst.alpha if alpha is None else alpha
    modes = least_load(inst) if start is None else np.array(start, dtype=int)
    for sweep in range(sweeps):
        moved = 0
        for i in range(inst.n):
            best_m, best_v = modes[i], np.inf
            for m in np.flatnonzero(inst.feasible[i]):
                trial = modes.copy()
                trial[i] = m
                loads = state_loads(inst, sset, trial)
                if loads[0] > inst.rho_max + 1e-12:
                    continue
                v = _own_value(inst, sset, i, m, delta(loads, inst.rv), lam, alpha)
                if v < best_v - 1e-9 or (m == modes[i] and v <= best_v + 1e-9):
                    best_m, best_v = m, v
            if best_m != modes[i]:
                modes[i] = best_m
                moved += 1
        if moved == 0:
            return dict(modes=modes, converged=True, sweeps=sweep + 1)
    return dict(modes=modes, converged=False, sweeps=sweeps)


def p6n(inst, sset, lam=None, alpha=None):
    """Myopic task-by-task: each task at delta(0), no pool, no equilibrium."""
    lam = inst.lam if lam is None else lam
    alpha = inst.alpha if alpha is None else alpha
    d0 = np.full(sset.hours.shape[0], float(delta(0.0, inst.rv)))
    modes = np.zeros(inst.n, dtype=int)
    for i in range(inst.n):
        vals = {m: _own_value(inst, sset, i, m, d0, lam, alpha) for m in np.flatnonzero(inst.feasible[i])}
        modes[i] = min(vals, key=lambda m: (vals[m], m))
    return dict(modes=modes)


def p7(inst, sset, **kw):
    return milp.solve(inst, sset, lam=0.0, **kw)


def p7d(inst, sset, **kw):
    return milp.solve(inst, sset, fixed_delta=float(delta(0.0, inst.rv)), **kw)


def p7p(inst, q: int, seed: int, plan_kw: dict | None = None, **kw):
    """Propagation-blind: planned with L instead of L~ (P = 0), on the same random draws.

    plan_kw: extra options of the planning set (e.g. human_D), as for the parent P8 (ADR 0022, decision 2)."""
    blind = replace(inst, P=np.zeros_like(inst.P))
    return milp.solve(blind, planning(blind, q=q, seed=seed, **(plan_kw or {})), **kw)


def p8(inst, sset, **kw):
    return milp.solve(inst, sset, **kw)


def p8c(inst, q: int, seed: int, plan_kw: dict | None = None, **kw):
    """Correlation-blind: planned on scenarios with all factor variances 0, on the same seed.

    plan_kw: extra options of the planning set (e.g. human_D), as for the parent P8 (ADR 0022, decision 2)."""
    return milp.solve(inst, planning(inst, q=q, seed=seed, independent=True, **(plan_kw or {})), **kw)


def p_mahala(inst, time_limit: float = 600.0):
    """Error counting without error economics (Mahala et al. 2024, pp. 2-6; ADR 0020, decision 7).

    min sum K x  s.t. one mode per task, normal load <= rho_max, sum V (1 - e_nom) x >= sum V (1 - e^H),
    and the AI modes without a human check (M2a, M2b, M4) excluded where e_nom > e^H.
    """
    n = inst.n
    e = nominal_errors(inst)
    V = inst.V.astype(float)
    allowed = inst.feasible.copy()
    for m in (M2A, M2B, M4):
        allowed[:, m] &= e[:, m] <= inst.eH
    rows, cols, vals, lb, ub = [], [], [], [], []
    for i in range(n):
        for m in range(NM):
            rows.append(i)
            cols.append(i * NM + m)
            vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
    r = n
    for i in range(n):
        for m in range(NM):
            rows += [r, r + 1]
            cols += [i * NM + m, i * NM + m]
            vals += [V[i] * inst.hours[i, m], V[i] * (1.0 - e[i, m])]
    lb += [-np.inf, float(np.sum(V * (1.0 - inst.eH)))]
    ub += [inst.rho_max * inst.H, np.inf]
    A = coo_matrix((vals, (rows, cols)), shape=(n + 2, n * NM)).tocsr()
    res = _milp(inst.K.reshape(-1), constraints=LinearConstraint(A, lb, ub), integrality=np.ones(n * NM),
                bounds=Bounds(np.zeros(n * NM), allowed.reshape(-1).astype(float)),
                options=dict(time_limit=time_limit, mip_rel_gap=1e-9, disp=False))
    modes = None if res.x is None else np.argmax(res.x.reshape(n, NM), axis=1)
    return dict(modes=modes, status=int(res.status), allowed=allowed)


POLICY_NAMES = ("P1", "P2", "P3", "P4", "P5", "P5-r", "P6", "P6-n", "P7", "P7-d", "P7-p", "P8", "P8-c", "P-Mahala")


def policy_plan(name: str, inst, plan, q: int, seed: int, gap: float = 1e-6, plan_kw: dict | None = None,
                time_limit: float = 600.0) -> dict:
    """One policy's plan for one instance (plan: the planning set drawn with (q, seed) and plan_kw)."""
    if name == "P1":
        return p1(inst)
    if name == "P2":
        return p2(inst)
    if name == "P3":
        return p3(inst)
    if name == "P4":
        return p4(inst)
    if name == "P5":
        return p5(inst)
    if name == "P5-r":
        return p5(inst, rule_first=True)
    if name == "P6":
        return p6(inst, plan)
    if name == "P6-n":
        return p6n(inst, plan)
    if name == "P7":
        return p7(inst, plan, gap=gap, time_limit=time_limit)
    if name == "P7-d":
        return p7d(inst, plan, gap=gap, time_limit=time_limit)
    if name == "P7-p":
        return p7p(inst, q, seed, plan_kw=plan_kw, gap=gap, time_limit=time_limit)
    if name == "P8":
        return p8(inst, plan, gap=gap, time_limit=time_limit)
    if name == "P8-c":
        return p8c(inst, q, seed, plan_kw=plan_kw, gap=gap, time_limit=time_limit)
    if name == "P-Mahala":
        return p_mahala(inst, time_limit=time_limit)
    raise ValueError(f"unknown policy {name!r}; the policies are {POLICY_NAMES}")


def all_policies(inst, plan, q: int, seed: int, gap: float = 1e-6, plan_kw: dict | None = None) -> dict:
    """Every policy's plan for one instance (plan: the planning set drawn with (q, seed) and plan_kw)."""
    return {name: policy_plan(name, inst, plan, q, seed, gap=gap, plan_kw=plan_kw) for name in POLICY_NAMES}
