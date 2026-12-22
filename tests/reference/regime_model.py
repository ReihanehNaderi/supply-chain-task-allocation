"""Reference for scenario v (the model of article Section 3 and online supplement S1), written independently of src/allocation.

Episode months j = 1..J with probability p = nu/chi each; in month j each component is stale for
sigma_c = min(1, max(0, tau_c - (j - 1))) of the month; the month is cut at those shares into
segments; affected cases (share chi of an exposed task) take the segment's component errors; surge
hours on M1 and M2 of exposed tasks; stakes (1 + eta); surge wages added to the fixed cost; one
review quality per state. Enumeration over every assignment whose normal load fits the pool.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from .formulas import (MODE_NAMES, agent_error, ai_error, case_error, case_hours, catch_share,
                       cvar_by_minimisation, effective_loss, fixed_cost, pool_hours, realised_share, review_quality)


def episode(par):
    tau = dict(rules=par["tau_rules"], ai=par["tau_AI"], people=par["tau_0"])
    J = math.ceil(max(1.0, *tau.values()) - 1e-12)
    months = []
    for j in range(1, J + 1):
        sig = {c: min(1.0, max(0.0, t - (j - 1))) for c, t in tau.items()}
        cuts = sorted({0.0, 1.0} | {v for v in sig.values() if 0.0 < v < 1.0})
        segs = [(b - a, {c: sig[c] >= b - 1e-12 for c in sig}) for a, b in zip(cuts[:-1], cuts[1:])]
        months.append((sig, segs))
    return par["nu"] / par["chi"], months


def _seg_inputs(par, i, stale):
    person = 1.0 if stale["people"] else par["eH"][i]
    rule = 1.0 if stale["rules"] else par["eR"][i]
    ai = par["step_stale"][i] if stale["ai"] else par["step_upd"][i]
    agent = par["agent_stale"][i] if stale["ai"] else par["agent_upd"][i]
    return person, rule, ai, agent


def _seg_error(par, i, mode, stale):
    person, rule, ai, agent = _seg_inputs(par, i, stale)
    phi, pi = par["phi"][i], par["pi"][i]
    if mode == "M0":
        return person
    if mode == "M1":
        return phi * rule + (1 - phi) * person
    if mode in ("M2a", "M2b"):
        f = par["f_a"] if mode == "M2a" else par["f_b"]
        if stale["ai"] and par["escalation"] == "none":
            t = s = f
        else:
            t = catch_share(par["A"][i], f)
            s = ai * t + (1 - ai) * f
        return ai * (1 - t) + s * person
    if mode == "M4":
        return pi * agent + (1 - pi) * person
    raise ValueError(mode)


def _seg_escalation(par, i, mode, stale):
    _, _, ai, _ = _seg_inputs(par, i, stale)
    f = par["f_a"] if mode == "M2a" else par["f_b"]
    if stale["ai"] and par["escalation"] == "none":
        return f
    t = catch_share(par["A"][i], f)
    return ai * t + (1 - ai) * f


def month_hours(par, i, mode, sig, segs):
    h = case_hours(par, i, mode)
    if not par["exposed"][i]:
        return h
    chi, g = par["chi"], par["gamma"]
    if mode == "M1":
        return (1 + g * sig["rules"]) * h
    if mode in ("M2a", "M2b"):
        f = par["f_a"] if mode == "M2a" else par["f_b"]
        t = catch_share(par["A"][i], f)
        e = par["eAI"][i]
        s_norm = e * t + (1 - e) * f
        s_aff = sum(length * _seg_escalation(par, i, mode, st) for length, st in segs)
        return (1 + g * sig["ai"]) * ((1 - chi) * s_norm + chi * s_aff) * par["h0"][i]
    return h


def _m3_error(par, a, q, d):
    if par["version"] == "derived":
        r, o = (1 - min(1.0, par["m"] * q)) * d, q * d
    else:
        r, o = par["r0"] * d / review_quality(par, 0.0), par["o"]
    return a * (1 - r) + (1 - a) * o


def solve(par, raw, tol: float = 1e-9) -> dict:
    n = len(par["V"])
    Lt = effective_loss(par)
    H = pool_hours(par)
    p, months = episode(par)
    states = np.asarray(raw["state"])
    W = np.asarray(raw["weights"])
    Q = len(W)
    choices = [[m for m in MODE_NAMES if par["feasible"][i][MODE_NAMES.index(m)]] for i in range(n)]
    # per (task, mode): per-scenario pieces that do not depend on the review quality
    pieces = {}
    for i in range(n):
        V = int(par["V"][i])
        for mode in choices[i]:
            plain = np.zeros(Q)
            m3 = []  # per scenario: list of (weight, a, q, scale)
            for k in range(Q):
                ai = ai_error(par, raw, k, i)
                agent = agent_error(par, raw, k, i)
                u = raw["U"][k][i]
                j = int(states[k])
                exposed_here = j > 0 and par["exposed"][i]
                scale = V * Lt[i] * ((1 + par["eta"]) if exposed_here else 1.0)
                if mode == "M3":
                    a = realised_share(V, u, ai)
                    parts = [(1.0, a, par["eH"][i])]
                    if exposed_here:
                        _, segs = months[j - 1]
                        parts = [((1 - par["chi"]), a, par["eH"][i])]
                        for length, st in segs:
                            person, _, ai_s, _ = _seg_inputs(par, i, st)
                            parts.append((par["chi"] * length, ai_s, person))
                    m3.append((scale, parts))
                else:
                    share = realised_share(V, u, case_error(par, i, mode, ai, agent))
                    if exposed_here:
                        _, segs = months[j - 1]
                        aff = sum(length * _seg_error(par, i, mode, st) for length, st in segs)
                        plain[k] = scale * ((1 - par["chi"]) * share + par["chi"] * aff)
                    else:
                        plain[k] = scale * share
            pieces[(i, mode)] = (plain, m3)
    best: dict = dict(objective=math.inf, modes=None)
    best_obj = math.inf
    for modes in itertools.product(*choices):
        rho0 = sum(par["V"][i] * case_hours(par, i, m) for i, m in enumerate(modes)) / H
        if rho0 > par["rho_max"] + tol:
            continue
        loads = [rho0] + [sum(par["V"][i] * month_hours(par, i, m, sig, segs) for i, m in enumerate(modes)) / H
                          for sig, segs in months]
        d = [review_quality(par, r) for r in loads]
        loss = np.zeros(Q)
        for i, m in enumerate(modes):
            plain, m3 = pieces[(i, m)]
            if m == "M3":
                for k, (scale, parts) in enumerate(m3):
                    loss[k] += scale * sum(wt * _m3_error(par, a, q, d[int(states[k])]) for wt, a, q in parts)
            else:
                loss += plain
        K = sum(fixed_cost(par, i, m) for i, m in enumerate(modes))
        K += sum(p * par["V"][i] * par["w"] * (month_hours(par, i, m, sig, segs) - case_hours(par, i, m))
                 for sig, segs in months for i, m in enumerate(modes))
        obj = K + float(W @ loss) + par["lam"] * cvar_by_minimisation(loss, W, par["alpha"])
        if obj < best_obj - 1e-12:
            best_obj = obj
            best = dict(objective=obj, modes=list(modes), loads=loads)
    return best
