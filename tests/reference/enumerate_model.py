"""Reference (a): direct enumeration of every feasible assignment (ADR 0020, decision 2).

For each task and mode the per-scenario loss vector is computed once from the reference formulas
(the M3 vector depends on the review quality, so its two parts are kept); every assignment whose load
respects rho_max is then scored on the true objective.
"""

from __future__ import annotations

import itertools

import numpy as np

from .formulas import (MODE_NAMES, agent_error, ai_error, case_error, case_hours, cvar_by_minimisation,
                       effective_loss, fixed_cost, pool_hours, realised_share, review_quality)


def _vectors(par, raw):
    n = len(par["V"])
    Q = len(raw["weights"])
    Lt = effective_loss(par)
    vec = {}
    for i in range(n):
        V = int(par["V"][i])
        for mode in MODE_NAMES:
            if not par["feasible"][i][MODE_NAMES.index(mode)]:
                continue
            if mode == "M3":
                a = np.array([realised_share(V, raw["U"][k][i], ai_error(par, raw, k, i)) for k in range(Q)])
                vec[(i, mode)] = ("M3", V * Lt[i], a)
            else:
                v = np.empty(Q)
                for k in range(Q):
                    ai = ai_error(par, raw, k, i)
                    agent = agent_error(par, raw, k, i)
                    v[k] = V * Lt[i] * realised_share(V, raw["U"][k][i], case_error(par, i, mode, ai, agent))
                vec[(i, mode)] = ("plain", v)
    return vec


def solve(par, raw, tol: float = 1e-9) -> dict:
    n = len(par["V"])
    H = pool_hours(par)
    vec = _vectors(par, raw)
    hours = {(i, m): par["V"][i] * case_hours(par, i, m) for (i, m) in vec}
    K = {(i, m): fixed_cost(par, i, m) for (i, m) in vec}
    choices = [[m for m in MODE_NAMES if (i, m) in vec] for i in range(n)]
    best: dict = dict(objective=np.inf, modes=None)
    best_obj = np.inf
    for modes in itertools.product(*choices):
        rho = sum(hours[(i, m)] for i, m in enumerate(modes)) / H
        if rho > par["rho_max"] + tol:
            continue
        d = review_quality(par, rho)
        loss = np.zeros(len(raw["weights"]))
        for i, m in enumerate(modes):
            item = vec[(i, m)]
            if item[0] == "plain":
                loss += item[1]
            else:
                _, VL, a = item
                q = par["eH"][i]
                if par["version"] == "derived":
                    r, o = (1 - min(1.0, par["m"] * q)) * d, q * d
                else:
                    r, o = par["r0"] * d / review_quality(par, 0.0), par["o"]
                loss += VL * (a * (1 - r) + (1 - a) * o)
        obj = sum(K[(i, m)] for i, m in enumerate(modes)) + float(np.dot(raw["weights"], loss)) \
            + par["lam"] * cvar_by_minimisation(loss, raw["weights"], par["alpha"])
        if obj < best_obj - 1e-12:
            best_obj = obj
            best = dict(objective=obj, modes=list(modes), rho=rho)
    return best
