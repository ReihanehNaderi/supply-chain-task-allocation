"""The true objective of any assignment (the model of article Section 3 and online supplement S1; ADR 0020, decision 7).

The evaluator never refuses an assignment: it takes delta at the realised load of every state,
extended above rho_max, and flags a normal load above rho_max and any infeasible mode.
It is written apart from the MILP's coefficient code: it sums the scenario losses directly.
"""

from __future__ import annotations

import numpy as np

from . import M3
from .core import cvar, delta


def state_loads(inst, sset, modes) -> np.ndarray:
    modes = np.asarray(modes, dtype=int)
    idx = np.arange(inst.n)
    return np.array([float(np.sum(inst.V * h[idx, modes])) / inst.H for h in sset.hours])


def scenario_losses(inst, sset, modes, d_states) -> np.ndarray:
    modes = np.asarray(modes, dtype=int)
    idx = np.arange(inst.n)
    loss = sset.base[:, idx, modes].sum(axis=1)
    is3 = modes == M3
    if is3.any():
        dk = np.asarray(d_states)[sset.state]
        loss = loss + (sset.m3x[:, is3] + sset.m3u[:, is3] * dk[:, None]).sum(axis=1)
    return loss


def own_loss(inst, sset, i: int, m: int, d_states) -> np.ndarray:
    """Per-scenario loss of task i alone in mode m, at the review quality of each state."""
    if m == M3:
        return sset.m3x[:, i] + sset.m3u[:, i] * np.asarray(d_states)[sset.state]
    return sset.base[:, i, m]


def evaluate(inst, sset, modes, lam: float | None = None, alpha: float | None = None) -> dict:
    lam = inst.lam if lam is None else lam
    alpha = inst.alpha if alpha is None else alpha
    modes = np.asarray(modes, dtype=int)
    idx = np.arange(inst.n)
    rho = state_loads(inst, sset, modes)
    d = delta(rho, inst.rv)
    loss = scenario_losses(inst, sset, modes, d)
    K = float(inst.K[idx, modes].sum())
    E = float(np.dot(sset.weights, loss))
    C = cvar(loss, alpha, sset.weights)
    return dict(objective=K + E + lam * C, fixed=K, expected=E, cvar=C, rho=rho, delta=d,
                over_capacity=float(max(0.0, rho[0] - inst.rho_max)),
                infeasible_modes=int((~inst.feasible[idx, modes]).sum()))
