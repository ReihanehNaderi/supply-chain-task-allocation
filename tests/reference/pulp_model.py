"""Reference (b): the P8 program written algebraically in PuLP from the model of article Section 3 and online supplement S1 (ADR 0020, decision 2).

Variables: x[i, m] binary; the lambda weights of the breakpoints of delta with one binary per segment
(SOS2); delta; u[i] = x[i, M3] * delta linearised by four inequalities; zeta and eta[k] for CVaR in the
Rockafellar-Uryasev form. Solved with HiGHS through highspy. Coefficients come from the reference
formulas, never from src/allocation.
"""

from __future__ import annotations

import pulp

from .enumerate_model import _vectors
from .formulas import MODE_NAMES, case_hours, fixed_cost, pool_hours, review_quality


def _breakpoints(par):
    up = par["rho_max"]
    pts = {0.0, up}
    if 0 < par["rho0"] < up:
        pts.add(par["rho0"])
    if par["s"] > 0 and par["beta0"] < par["beta_max"]:
        cap = par["rho0"] + (par["beta_max"] - par["beta0"]) / par["s"]
        if max(0.0, par["rho0"]) < cap < up:
            pts.add(cap)
    return sorted(pts)


def solve(par, raw, gap: float = 1e-9, time_limit: float = 600.0) -> dict:
    n = len(par["V"])
    wts = list(raw["weights"])
    Q = len(wts)
    H = pool_hours(par)
    vec = _vectors(par, raw)
    prob = pulp.LpProblem("P8_reference", pulp.LpMinimize)
    x = {(i, m): prob.add_variable(f"x_{i}_{m}", cat="Binary") for (i, m) in vec}
    bps = _breakpoints(par)
    lam = [prob.add_variable(f"lam_{b}", lowBound=0) for b in range(len(bps))]
    seg = [prob.add_variable(f"seg_{s}", cat="Binary") for s in range(len(bps) - 1)]
    dlt = prob.add_variable("delta", lowBound=0, upBound=1)
    u = {i: prob.add_variable(f"u_{i}", lowBound=0, upBound=1) for i in range(n) if (i, "M3") in vec}
    zeta = prob.add_variable("zeta")
    eta = [prob.add_variable(f"eta_{k}", lowBound=0) for k in range(Q)]

    for i in range(n):
        prob += pulp.lpSum(x[(i, m)] for m in MODE_NAMES if (i, m) in vec) == 1
    prob += pulp.lpSum(lam) == 1
    prob += pulp.lpSum(seg) == 1
    prob += lam[0] <= seg[0]
    for b in range(1, len(bps) - 1):
        prob += lam[b] <= seg[b - 1] + seg[b]
    prob += lam[-1] <= seg[-1]
    prob += pulp.lpSum(par["V"][i] * case_hours(par, i, m) * x[(i, m)] for (i, m) in vec) \
        == H * pulp.lpSum(lam[b] * bps[b] for b in range(len(bps)))
    prob += dlt == pulp.lpSum(lam[b] * review_quality(par, bps[b]) for b in range(len(bps)))
    for i, ui in u.items():
        prob += ui <= dlt
        prob += ui <= x[(i, "M3")]
        prob += ui >= dlt - 1 + x[(i, "M3")]

    d0 = review_quality(par, 0.0)

    def m3_terms(i, k):
        _, VL, a = vec[(i, "M3")]
        ak = float(a[k])
        q = par["eH"][i]
        if par["version"] == "derived":
            return VL * ak, VL * ((1 - ak) * q - ak * (1 - min(1.0, par["m"] * q)))
        return VL * (ak + (1 - ak) * par["o"]), -VL * ak * par["r0"] / d0

    def loss(k):
        terms = []
        for (i, m), item in vec.items():
            if item[0] == "plain":
                terms.append(float(item[1][k]) * x[(i, m)])
            else:
                cx, cu = m3_terms(i, k)
                terms.append(cx * x[(i, m)])
                terms.append(cu * u[i])
        return pulp.lpSum(terms)

    for k in range(Q):
        prob += eta[k] >= loss(k) - zeta
    # expected loss, aggregated per variable
    exp_terms = []
    for (i, m), item in vec.items():
        if item[0] == "plain":
            exp_terms.append(sum(wts[k] * float(item[1][k]) for k in range(Q)) * x[(i, m)])
        else:
            cx = sum(wts[k] * m3_terms(i, k)[0] for k in range(Q))
            cu = sum(wts[k] * m3_terms(i, k)[1] for k in range(Q))
            exp_terms += [cx * x[(i, m)], cu * u[i]]
    prob += (pulp.lpSum(fixed_cost(par, i, m) * x[(i, m)] for (i, m) in vec) + pulp.lpSum(exp_terms)
             + par["lam"] * (zeta + pulp.lpSum(wts[k] * eta[k] for k in range(Q)) / (1 - par["alpha"])))
    status = prob.solve(pulp.HiGHS(msg=False, gapRel=gap, timeLimit=time_limit))
    modes = [next(m for m in MODE_NAMES if (i, m) in vec and (x[(i, m)].value() or 0) > 0.5) for i in range(n)]
    return dict(status=pulp.LpStatus[status], objective=pulp.value(prob.objective), modes=modes)
