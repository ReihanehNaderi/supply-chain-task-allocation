"""Synthetic instances on the catalogue's tasks for the simulator checks (ADR 0021, decision 16: V&V runs use
synthetic instances). The task ids, decision types, feasible modes and the 39 links come from the catalogue;
every parameter value is drawn at random here, never taken from the calibrated tables."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from allocation_helpers import NM  # noqa: F401  (puts src on the path)
from allocation import MODES
from allocation.core import Reviewer
from allocation.data import Instance, Regime

REPO = Path(__file__).resolve().parents[1]
CAT = list(csv.DictReader(open(REPO / "data" / "raw" / "task-catalogue.csv", encoding="utf-8")))
LINKS = list(csv.DictReader(open(REPO / "data" / "raw" / "propagation-links.csv", encoding="utf-8")))
TASKS = [r["task_id"] for r in CAT]
POS = {t: i for i, t in enumerate(TASKS)}
ARM = "synthetic-arm"


def catalogue_instance(seed: int = 0, scarcity: float = 0.6, family: str = "probit", version: str = "derived",
                       rho_D: float = 0.3, rho_S: float = 0.05, var_D: float = 0.5, var_S: float = 0.2,
                       quiet: bool = False, regime: bool = False, beta0: float | None = None) -> Instance:
    """A synthetic instance with the catalogue's structure. quiet: every error rate 0 (for traces)."""
    rng = np.random.default_rng(seed)
    n = len(TASKS)
    V = rng.integers(150, 600, n)
    L = rng.lognormal(np.log(150), 0.8, n)
    P = np.zeros((n, n))
    for r in LINKS:
        P[POS[r["from_task"]], POS[r["to_task"]]] = rng.uniform(0.05, 0.4)
    h0 = rng.uniform(0.05, 0.4, n)
    phi = rng.uniform(0.2, 0.9, n)
    feasible = np.zeros((n, NM), dtype=bool)
    for r in CAT:
        for m in r["feasible_modes"].split():
            feasible[POS[r["task_id"]], MODES.index(m)] = True
    eAI = rng.uniform(0.01, 0.3, n)
    F = np.zeros((n, NM))
    F[:, 1] = rng.uniform(100, 1000, n)
    F[:, 2] = F[:, 3] = F[:, 4] = rng.uniform(200, 1500, n)
    F[:, 5] = rng.uniform(400, 3000, n)
    rv = Reviewer(version=version, beta0=float(rng.uniform(0.2, 0.5)) if beta0 is None else beta0,
                  s=float(rng.uniform(0.2, 1.0)), beta_max=0.85, rho0=float(rng.uniform(0.5, 0.8)),
                  m=float(rng.uniform(1.0, 3.0)))
    eH = rng.uniform(0.01, 0.08, n)
    eA = np.clip(eAI * rng.uniform(0.8, 1.5, n), 0, 1)
    eR = np.full(n, 0.002)
    if quiet:
        eH, eAI, eA, eR = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    inst = Instance(arm=ARM, task_ids=list(TASKS), decision_type=[r["decision_type"] for r in CAT],
                    archetype=[r["archetype"] for r in CAT], V=V, L=L, P=P, phi=phi, eH=eH, h0=h0,
                    hR=h0 * rng.uniform(0.2, 0.8, n), mu=np.where(rng.random(n) < 0.5, 0.0, 0.1 * h0), eAI=eAI,
                    A=rng.uniform(0.5, 0.9, n), cAI=rng.uniform(0.001, 0.05, n), pi=rng.uniform(0.5, 1.0, n), eA=eA,
                    kappa=rng.uniform(1, 6, n), eR=eR, cR=np.full(n, 0.05), F=F, feasible=feasible, w=45.0,
                    s_pool=scarcity, rho_max=1.0, f_a=0.05, f_b=0.2, var_D=var_D, var_S=var_S, lam=1.0, alpha=0.9,
                    rv=rv, step_model=[ARM] * n, agent_model=[ARM] * n, rho_D=rho_D, rho_S=rho_S, family=family)
    if regime:
        inst = with_regime(inst, rng)
    return inst


def with_regime(inst: Instance, rng=None, exposed=("E3-10", "E3-11", "E2-06"), chi: float = 0.3, nu: float = 0.02,
                tau_rules: float = 1.5, tau_AI: float = 2.0, tau_0: float = 0.5, gamma: float = 0.5,
                eta: float = 0.25, escalation: str = "none") -> Instance:
    rng = rng if rng is not None else np.random.default_rng(99)
    n = inst.n
    ex = np.zeros(n, dtype=bool)
    ex[[POS[t] for t in exposed]] = True
    stale = np.where(ex, rng.uniform(0.3, 0.8, n), 0.0)
    upd = np.where(ex, rng.uniform(0.02, 0.1, n), 0.0)
    reg = Regime(family="classification", exposed=ex, chi=chi, nu=nu, tau_rules=tau_rules, tau_AI=tau_AI,
                 tau_0=tau_0, gamma=gamma, eta=eta, step_stale=stale, step_upd=upd, agent_stale=stale.copy(),
                 agent_upd=upd.copy(), escalation=escalation)
    return replace(inst, regime=reg)


def plan(inst: Instance, mode: int) -> np.ndarray:
    """Every task in `mode` where feasible, M0 otherwise."""
    m = np.full(inst.n, mode)
    m[~inst.feasible[np.arange(inst.n), m]] = 0
    return m


def mixed_plan(inst: Instance, seed: int = 3) -> np.ndarray:
    """A random feasible plan."""
    rng = np.random.default_rng(seed)
    return np.array([rng.choice(np.flatnonzero(inst.feasible[i])) for i in range(inst.n)])
