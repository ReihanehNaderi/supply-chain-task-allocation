"""The P8 program: exact matrix formulation solved by HiGHS through scipy (ADR 0015 decision 1; ADR 0020).

Variables, in order:
  x[i, m]                binary, one mode per task (infeasible modes have upper bound 0)
  per state s (0 normal, j an episode month):
    lambda^s_b           weights on the breakpoints of delta (SOS2 with one binary per segment)
    z^s_g                one binary per segment
    d^s                  review quality delta at the state's load
    u^s_i                x[i, M3] * d^s, linearised exactly: u <= d, u <= x, u >= d - 1 + x, u >= 0
  zeta, eta_k            CVaR in the Rockafellar-Uryasev form, with scenario weights w_k
The normal state's breakpoints end at rho_max, which enforces the pool capacity. Scenario k uses
the u-vector of its state. The objective is sum K x + sum_k w_k loss_k + lam (zeta + sum_k w_k eta_k / (1 - alpha)).
"""

from __future__ import annotations

import time

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from . import M3, NM
from .core import breakpoints, delta


TARGET = 1e4   # largest coefficient after scaling


def highs_version() -> str:
    """Version of the HiGHS solver bundled with scipy (ADR 0020, decision 8)."""
    try:
        from scipy.optimize._highspy import _core as h
        return f"{h.HIGHS_VERSION_MAJOR}.{h.HIGHS_VERSION_MINOR}.{h.HIGHS_VERSION_PATCH}"
    except Exception:  # pragma: no cover - private module layout may change between scipy releases
        return "unknown"


def _scale(*arrays) -> float:
    big = max((float(np.abs(a).max()) for a in arrays if np.size(a)), default=0.0)
    return max(1.0, big / TARGET)


def _rows():
    rows, cols, vals, lb, ub = [], [], [], [], []

    def add(entries, lo, hi):
        r = len(lb)
        for j, v in entries:
            rows.append(r)
            cols.append(j)
            vals.append(v)
        lb.append(lo)
        ub.append(hi)
    return rows, cols, vals, lb, ub, add


def solve(inst, sset, lam: float | None = None, alpha: float | None = None, gap: float = 1e-6,
          time_limit: float = 600.0, fixed_delta: float | None = None) -> dict:
    """Solve P8 (or a planning variant) on a scenario set.

    fixed_delta: plan with delta fixed at this value in every state, no dilution term (P7-d); the
    capacity constraint on the normal load is kept.
    """
    lam = inst.lam if lam is None else lam
    alpha = inst.alpha if alpha is None else alpha
    n, Q = inst.n, sset.size
    S = sset.hours.shape[0]
    V = inst.V.astype(float)
    w = sset.weights
    nx = n * NM
    ix = lambda i, m: i * NM + m  # noqa: E731
    col = nx
    states = []
    if fixed_delta is None:
        for s in range(S):
            bps = breakpoints(inst.rv, float(sset.upper[s]))
            K = len(bps)
            st = dict(bps=bps, dv=[float(delta(b, inst.rv)) for b in bps], lam0=col, z0=col + K, d=col + 2 * K - 1,
                      u0=col + 2 * K)
            col += 2 * K + n
            states.append(st)
    izeta = col
    ieta0 = col + 1
    N = ieta0 + Q

    rows, cols, vals, lb, ub, add = _rows()
    for i in range(n):
        add([(ix(i, m), 1.0) for m in range(NM)], 1.0, 1.0)
    if fixed_delta is None:
        for s, st in enumerate(states):
            K = len(st["bps"])
            lam_c = [st["lam0"] + b for b in range(K)]
            z_c = [st["z0"] + g for g in range(K - 1)]
            add([(c, 1.0) for c in lam_c], 1.0, 1.0)
            add([(c, 1.0) for c in z_c], 1.0, 1.0)
            add([(lam_c[0], 1.0), (z_c[0], -1.0)], -np.inf, 0.0)
            for b in range(1, K - 1):
                add([(lam_c[b], 1.0), (z_c[b - 1], -1.0), (z_c[b], -1.0)], -np.inf, 0.0)
            add([(lam_c[-1], 1.0), (z_c[-1], -1.0)], -np.inf, 0.0)
            load = [(ix(i, m), V[i] * sset.hours[s][i, m]) for i in range(n) for m in range(NM)
                    if sset.hours[s][i, m] != 0.0]
            add(load + [(lam_c[b], -inst.H * st["bps"][b]) for b in range(K)], 0.0, 0.0)
            add([(st["d"], 1.0)] + [(lam_c[b], -st["dv"][b]) for b in range(K)], 0.0, 0.0)
            for i in range(n):
                u = st["u0"] + i
                add([(u, 1.0), (st["d"], -1.0)], -np.inf, 0.0)
                add([(u, 1.0), (ix(i, M3), -1.0)], -np.inf, 0.0)
                add([(u, 1.0), (st["d"], -1.0), (ix(i, M3), -1.0)], -1.0, np.inf)
    else:
        load = [(ix(i, m), V[i] * sset.hours[0][i, m]) for i in range(n) for m in range(NM)
                if sset.hours[0][i, m] != 0.0]
        add(load, -np.inf, inst.rho_max * inst.H)
    A_top = coo_matrix((vals, (rows, cols)), shape=(len(lb), N)).tocsr()

    # scenario rows: loss_k(x, u) - zeta - eta_k <= 0
    Ax = sset.base.copy()
    if fixed_delta is None:
        Ax[:, :, M3] = sset.m3x
    else:
        Ax[:, :, M3] = sset.m3x + sset.m3u * fixed_delta
    Ax = Ax.reshape(Q, nx)
    Aus = [np.where((sset.state == s)[:, None], sset.m3u, 0.0) for s in range(len(states))]
    # scale the objective and the scenario rows so that the largest coefficient is TARGET (zeta and eta are in
    # scaled units). HiGHS failed on unscaled coefficients near 6e9; scaling to order 1 instead would let its
    # default absolute MIP gap (1e-6) stop the search before the relative gap is reached.
    scale = _scale(Ax, inst.K[inst.feasible], *Aus)
    Ax = Ax / scale
    blocks = [csr_matrix(Ax)]
    c = np.zeros(N)
    c[:nx] = inst.K.reshape(-1) / scale + w @ Ax
    if fixed_delta is None:
        for s, st in enumerate(states):
            K = len(st["bps"])
            pad = csr_matrix((Q, 2 * K))
            Au = Aus[s] / scale
            blocks += [pad, csr_matrix(Au)]
            c[st["u0"]:st["u0"] + n] = w @ Au
    tail = np.zeros((Q, 1 + Q))
    tail[:, 0] = -1.0
    tail[np.arange(Q), 1 + np.arange(Q)] = -1.0
    blocks.append(csr_matrix(tail))
    A_scn = hstack(blocks).tocsr()
    A = vstack([A_top, A_scn]).tocsr()
    lb_all = np.concatenate([lb, np.full(Q, -np.inf)])
    ub_all = np.concatenate([ub, np.zeros(Q)])
    c[izeta] = lam
    c[ieta0:] = lam * w / (1.0 - alpha)

    lbv, ubv = np.zeros(N), np.ones(N)
    ubv[:nx] = inst.feasible.reshape(-1).astype(float)
    integ = np.zeros(N)
    integ[:nx] = 1
    for st in states:
        K = len(st["bps"])
        ubv[st["lam0"]:st["lam0"] + K] = 1.0
        integ[st["z0"]:st["z0"] + K - 1] = 1
    lbv[izeta], ubv[izeta] = -np.inf, np.inf
    ubv[ieta0:] = np.inf

    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A, lb_all, ub_all), integrality=integ, bounds=Bounds(lbv, ubv),
               options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False))
    secs = time.perf_counter() - t0
    modes = None if res.x is None else np.argmax(res.x[:nx].reshape(n, NM), axis=1)
    d_states = None if res.x is None or fixed_delta is not None else np.array([res.x[st["d"]] for st in states])
    return dict(status=int(res.status), message=res.message,
                objective=None if res.x is None else float(res.fun) * scale,
                gap=getattr(res, "mip_gap", None), seconds=secs, modes=modes, delta=d_states, nvars=N, nnz=A.nnz,
                instance_hash=inst.hash(), scipy=scipy.__version__, highs=highs_version(), seed=sset.seed, q=Q,
                requested_gap=gap,
                scale=scale)


def solve_bands(inst, sset, B: int = 6, lam: float | None = None, alpha: float | None = None,
                gap: float = 1e-6, time_limit: float = 600.0) -> dict:
    """Check formulation (ADR 0015): B load bands of the normal state, delta at the top of each band."""
    if sset.hours.shape[0] != 1:
        raise ValueError("the band formulation is a check for the one-state model")
    lam = inst.lam if lam is None else lam
    alpha = inst.alpha if alpha is None else alpha
    n, Q, nx = inst.n, sset.size, inst.n * NM
    V = inst.V.astype(float)
    edges = np.linspace(0.0, inst.rho_max, B + 1)
    lo, hi = edges[:-1], edges[1:]
    d_b = delta(hi, inst.rv)
    iz, iy = nx, nx + B
    izeta = nx + B + n * B
    N = izeta + 1 + Q
    rows, cols, vals, lb, ub, add = _rows()
    for i in range(n):
        add([(i * NM + m, 1.0) for m in range(NM)], 1.0, 1.0)
    add([(iz + b, 1.0) for b in range(B)], 1.0, 1.0)
    for i in range(n):
        for b in range(B):
            y = iy + i * B + b
            add([(y, 1.0), (i * NM + M3, -1.0)], -np.inf, 0.0)
            add([(y, 1.0), (iz + b, -1.0)], -np.inf, 0.0)
            add([(y, 1.0), (i * NM + M3, -1.0), (iz + b, -1.0)], -1.0, np.inf)
    load = [(i * NM + m, V[i] * sset.hours[0][i, m]) for i in range(n) for m in range(NM)]
    add(load + [(iz + b, -inst.H * hi[b]) for b in range(B)], -np.inf, 0.0)
    add(load + [(iz + b, -inst.H * lo[b]) for b in range(B)], 0.0, np.inf)
    A_top = coo_matrix((vals, (rows, cols)), shape=(len(lb), N)).tocsr()
    Ax = sset.base.copy()
    Ax[:, :, M3] = sset.m3x
    Ax = Ax.reshape(Q, nx)
    Ay = (sset.m3u[:, :, None] * d_b[None, None, :]).reshape(Q, n * B)
    scale = _scale(Ax, Ay, inst.K[inst.feasible])
    Ax, Ay = Ax / scale, Ay / scale
    tail = np.zeros((Q, 1 + Q))
    tail[:, 0] = -1.0
    tail[np.arange(Q), 1 + np.arange(Q)] = -1.0
    A_scn = hstack([csr_matrix(Ax), csr_matrix((Q, B)), csr_matrix(Ay), csr_matrix(tail)]).tocsr()
    A = vstack([A_top, A_scn]).tocsr()
    w = sset.weights
    c = np.zeros(N)
    c[:nx] = inst.K.reshape(-1) / scale + w @ Ax
    c[iy:iy + n * B] = w @ Ay
    c[izeta] = lam
    c[izeta + 1:] = lam * w / (1.0 - alpha)
    lbv, ubv = np.zeros(N), np.ones(N)
    ubv[:nx] = inst.feasible.reshape(-1).astype(float)
    lbv[izeta], ubv[izeta] = -np.inf, np.inf
    ubv[izeta + 1:] = np.inf
    integ = np.zeros(N)
    integ[:nx + B] = 1
    res = milp(c, constraints=LinearConstraint(A, np.concatenate([lb, np.full(Q, -np.inf)]),
                                               np.concatenate([ub, np.zeros(Q)])),
               integrality=integ, bounds=Bounds(lbv, ubv), options=dict(time_limit=time_limit, mip_rel_gap=gap,
                                                                        disp=False))
    modes = None if res.x is None else np.argmax(res.x[:nx].reshape(n, NM), axis=1)
    return dict(status=int(res.status), objective=None if res.x is None else float(res.fun) * scale, modes=modes)


def fixed_point(inst, sset, lam: float | None = None, alpha: float | None = None, iters: int = 30,
                damping: float = 0.5, gap: float = 1e-6) -> dict:
    """Check formulation (ADR 0015): plan at a fixed delta, recompute it at the realised load, repeat."""
    from .evaluate import state_loads
    d = float(delta(0.0, inst.rv))
    trace = []
    sol = None
    for it in range(iters):
        sol = solve(inst, sset, lam=lam, alpha=alpha, gap=gap, fixed_delta=d)
        rho = state_loads(inst, sset, sol["modes"])[0]
        d_real = float(delta(rho, inst.rv))
        trace.append((d, d_real))
        if abs(d_real - d) < 1e-6:
            return dict(converged=True, iterations=it + 1, modes=sol["modes"], trace=trace)
        d = damping * d + (1 - damping) * d_real
    return dict(converged=False, iterations=iters, modes=None if sol is None else sol["modes"], trace=trace)
