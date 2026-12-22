"""Stage 7: hand-solved cases and the independent reference against the evaluator (ADR 0020).

The hand cases have closed-form answers worked out below. They use one scenario of weight 1, so that
CVaR equals the loss and the objective is K + (1 + lambda) * loss. A later step adds the MILP to the solvers
checked here.
"""

from __future__ import annotations

import ast
import itertools
from pathlib import Path

import numpy as np
import pytest

from allocation_helpers import params_of, raw_of, synthetic
from allocation import M0, M3, M4, NM, milp
from allocation.core import Reviewer
from allocation.data import Instance
from allocation.evaluate import evaluate
from allocation.scenarios import ScenarioSet, planning
from reference import enumerate_model
from reference.formulas import objective as ref_objective

REF_DIR = Path(__file__).resolve().parent / "reference"
RV = Reviewer(version="derived", beta0=0.4, s=0.5, beta_max=0.8, rho0=0.6, m=2.0)


def tiny(n, feasible_modes, **kw) -> Instance:
    feasible = np.zeros((n, NM), dtype=bool)
    feasible[:, feasible_modes] = True
    z = np.zeros(n)
    base = dict(arm="hand", task_ids=[f"H{i}" for i in range(n)], decision_type=["x"] * n, archetype=["x"] * n,
                V=np.full(n, 100), L=np.full(n, 200.0), P=np.zeros((n, n)), phi=z.copy(), eH=np.full(n, 0.02),
                h0=np.ones(n), hR=np.ones(n), mu=z.copy(), eAI=np.full(n, 0.3), A=np.full(n, 0.5),
                cAI=np.full(n, 0.01), pi=np.ones(n), eA=np.full(n, 0.3), kappa=np.ones(n), eR=z.copy(), cR=z.copy(),
                F=np.zeros((n, NM)), feasible=feasible, w=45.0, s_pool=1.0, rho_max=1.0, f_a=0.05, f_b=0.2,
                var_D=0.0, var_S=0.0, lam=1.0, alpha=0.95, rv=RV, step_model=["M"] * n, agent_model=["M"] * n)
    base.update(kw)
    return Instance(**base)


def one_scenario(inst) -> ScenarioSet:
    """Expected-value coefficients worked out by hand from the model of article Section 3 and online supplement S1 (one scenario)."""
    n = inst.n
    VL = inst.V * inst.L                      # P = 0, so L~ = L
    base = np.zeros((1, n, NM))
    base[0, :, M0] = VL * inst.eH
    base[0, :, M4] = VL * (inst.pi * inst.eA + (1 - inst.pi) * inst.eH)
    e, q, m = inst.eAI, inst.eH, inst.rv.m
    m3x = (VL * e)[None, :]
    m3u = (VL * ((1 - e) * q - e * (1 - np.minimum(1, m * q))))[None, :]
    hours = np.zeros((1, n, NM))
    hours[0, :, M0] = inst.h0
    hours[0, :, M3] = inst.hR
    hours[0, :, M4] = (1 - inst.pi) * inst.h0 + inst.mu
    return ScenarioSet(weights=np.ones(1), state=np.zeros(1, dtype=int), hours=hours, upper=np.array([inst.rho_max]),
                       base=base, m3x=m3x, m3u=m3u, seed=0, kind="hand")


def brute_force(inst, sset):
    best = (np.inf, None)
    for modes in itertools.product(*[np.flatnonzero(inst.feasible[i]) for i in range(inst.n)]):
        ev = evaluate(inst, sset, np.array(modes))
        if ev["rho"][0] <= inst.rho_max + 1e-12 and ev["objective"] < best[0] - 1e-9:
            best = (ev["objective"], list(modes))
    return best


def milp_solver(inst, sset):
    res = milp.solve(inst, sset, gap=1e-9)
    assert res["status"] == 0, res["message"]
    ev = evaluate(inst, sset, res["modes"])
    assert res["objective"] == pytest.approx(ev["objective"], rel=1e-7)   # the model objective is the true one
    return res["objective"], list(res["modes"])


SOLVERS = {"evaluator brute force": brute_force, "milp": milp_solver}


# ------------------------------------------------------------------------------------------- boundary
def test_references_never_import_the_production_code():
    for f in REF_DIR.glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name.split(".")[0] == "allocation" for a in node.names), f
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "allocation", f


# ------------------------------------------------------------------------------------------- hand cases
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("F3, winner", [(1100.0, M3), (1200.0, M0)])
def test_hand_one_task_break_even(solver, F3, winner):
    """One task, {M0, M3}. V L = 20,000, H = 50, M3 load 0.4 < rho0, so delta = 0.6.

    M0: K = 100 * 45 * 0.5 = 2,250; loss = 20,000 * 0.04 = 800; objective 2,250 + 2 * 800 = 3,850.
    M3: r = (1 - 2 * 0.04) * 0.6 = 0.552, o = 0.024, error = 0.05 * 0.448 + 0.95 * 0.024 = 0.0452,
        loss = 904; K = F3 + 100 * (0.01 + 45 * 0.2) = F3 + 901; objective F3 + 2,709.
    Break-even F3* = 1,141.
    """
    inst = tiny(1, [M0, M3], eH=np.array([0.04]), eAI=np.array([0.05]), h0=np.array([0.5]), hR=np.array([0.2]),
                F=np.array([[0, 0, 0, 0, F3, 0.0]]))
    obj, modes = SOLVERS[solver](inst, one_scenario(inst))
    assert modes == [winner]
    assert obj == pytest.approx(3850.0 if winner == M0 else F3 + 2709.0, rel=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_hand_two_tasks_sharing_the_pool(solver):
    """Two equal tasks, {M3, M4}; M4 is the AI alone (pi = 1, no hours). H = 200, hR = 1, V = 100.

    One M3: load 0.5 < rho0 = 0.6, delta = 0.6. Two M3: load 1.0, beta = 0.4 + 0.5 * 0.4, delta = 0.4.
    c = e (1 - m q) - (1 - e) q = 0.3 * 0.96 - 0.7 * 0.02 = 0.274; M3 error = 0.3 - 0.274 delta.
    M4: K = 1, loss 6,000 -> 12,001. M3 at 0.6: K = 4,501, loss 2,712 -> 9,925. At 0.4: loss 3,808 -> 12,117.
    (M3, M4) = 21,926 < (M4, M4) = 24,002 < (M3, M3) = 24,234: dilution stops the second approval.
    """
    inst = tiny(2, [M3, M4])
    obj, modes = SOLVERS[solver](inst, one_scenario(inst))
    assert sorted(modes) == [M3, M4]
    assert obj == pytest.approx(21926.0, rel=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("eAI, eH, winner", [(0.05, 0.1, M4), (0.3, 0.02, M3)])
def test_hand_lemma_1_prime(solver, eAI, eH, winner):
    """Review pays only if c = e (1 - m q) - (1 - e) q > 0 (Lemma 1').

    (0.05, 0.1): c = 0.04 - 0.095 < 0, so M3 adds error and hours and is never chosen.
    (0.3, 0.02) with hR = 0.01: c = 0.274 > 0 and review is cheap, so M3 is chosen.
    """
    inst = tiny(1, [M3, M4], eAI=np.array([eAI]), eA=np.array([eAI]), eH=np.array([eH]), hR=np.array([0.01]))
    _, modes = SOLVERS[solver](inst, one_scenario(inst))
    assert modes == [winner]


# ------------------------------------------------------------------------------------------- reference vs evaluator
@pytest.mark.parametrize("version", ["derived", "global"])
def test_reference_objective_equals_the_evaluator(version):
    rng = np.random.default_rng(0)
    for seed in range(12):
        inst = synthetic(4, seed, scarcity=float(rng.uniform(0.3, 1.2)), version=version)
        s = planning(inst, q=60, seed=seed + 100)
        par, raw = params_of(inst), raw_of(s)
        for _ in range(6):
            modes = [int(rng.choice(np.flatnonzero(inst.feasible[i]))) for i in range(inst.n)]
            ev = evaluate(inst, s, np.array(modes))
            ref = ref_objective(par, raw, [["M0", "M1", "M2a", "M2b", "M3", "M4"][m] for m in modes])
            assert ev["rho"][0] == pytest.approx(ref["rho"], rel=1e-12)
            assert ev["objective"] == pytest.approx(ref["objective"], rel=1e-9)


def test_enumeration_reference_finds_the_hand_optimum_of_its_own_objective():
    inst = synthetic(3, 42, scarcity=0.6)
    s = planning(inst, q=40, seed=9)
    best = enumerate_model.solve(params_of(inst), raw_of(s))
    names = ["M0", "M1", "M2a", "M2b", "M3", "M4"]
    ev = evaluate(inst, s, np.array([names.index(m) for m in best["modes"]]))
    assert ev["objective"] == pytest.approx(best["objective"], rel=1e-9)
