"""Test helpers for src/allocation: synthetic placeholder instances and plain-parameter exports.

Synthetic instances are placeholders in plausible ranges, NOT calibration (as in the Stage 3
prototype). `params_of` and `raw_of` hand the independent references plain numbers only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from allocation import NM  # noqa: E402
from allocation.core import Reviewer  # noqa: E402
from allocation.data import Instance  # noqa: E402


def synthetic(n: int, seed: int, scarcity: float = 0.5, version: str = "derived", var_D: float = 0.5,
              var_S: float = 0.2, lam: float = 1.0, alpha: float = 0.9, family: str = "probit",
              rho_D: float = 0.3, rho_S: float = 0.05) -> Instance:
    rng = np.random.default_rng(seed)
    V = rng.integers(5, 400, n)
    L = rng.lognormal(np.log(150), 1.0, n)
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.3:
                P[i, j] = rng.uniform(0.05, 0.4)
    h0 = rng.uniform(0.05, 0.5, n)
    phi = np.where(rng.random(n) < 0.2, 0.0, rng.uniform(0.2, 0.9, n))
    eAI = rng.uniform(0.01, 0.4, n)
    feasible = np.ones((n, NM), dtype=bool)
    feasible[phi == 0, 1] = False
    must = rng.random(n) < 0.15
    feasible[must] = False
    feasible[must, 0] = feasible[must, 4] = True
    F = np.zeros((n, NM))
    F[:, 1] = rng.uniform(100, 1000, n)
    F[:, 2] = F[:, 3] = F[:, 4] = rng.uniform(200, 1500, n)
    F[:, 5] = rng.uniform(400, 3000, n)
    rv = Reviewer(version=version, beta0=float(rng.uniform(0.2, 0.6)), s=float(rng.uniform(0.2, 1.5)),
                  beta_max=0.85, rho0=float(rng.uniform(0.3, 0.7)), m=float(rng.uniform(1.0, 3.0)))
    return Instance(arm="synthetic", task_ids=[f"T{i}" for i in range(n)], decision_type=["x"] * n,
                    archetype=["x"] * n, V=V, L=L, P=P, phi=phi, eH=rng.uniform(0.01, 0.08, n), h0=h0,
                    hR=h0 * rng.uniform(0.2, 0.8, n), mu=np.where(rng.random(n) < 0.5, 0.0, 0.1 * h0),
                    eAI=eAI, A=rng.uniform(0.5, 0.9, n), cAI=rng.uniform(0.001, 0.05, n), pi=rng.uniform(0.5, 1.0, n),
                    eA=np.clip(eAI * rng.uniform(0.8, 1.5, n), 0, 1), kappa=rng.uniform(1, 6, n),
                    eR=np.full(n, 0.002), cR=np.full(n, 0.05), F=F, feasible=feasible, w=45.0, s_pool=scarcity,
                    rho_max=1.0, f_a=0.05, f_b=0.2, var_D=var_D, var_S=var_S, lam=lam, alpha=alpha, rv=rv,
                    step_model=["M"] * n, agent_model=["M"] * n, rho_D=rho_D, rho_S=rho_S, family=family)


def params_of(inst: Instance) -> dict:
    """Plain parameters for the references (no allocation objects)."""
    rv = inst.rv
    return dict(V=[int(v) for v in inst.V], L=list(map(float, inst.L)), P=inst.P.tolist(),
                phi=list(map(float, inst.phi)), eH=list(map(float, inst.eH)), h0=list(map(float, inst.h0)),
                hR=list(map(float, inst.hR)), mu=list(map(float, inst.mu)), eAI=list(map(float, inst.eAI)),
                A=list(map(float, inst.A)), cAI=list(map(float, inst.cAI)), pi=list(map(float, inst.pi)),
                eA=list(map(float, inst.eA)), kappa=list(map(float, inst.kappa)), eR=list(map(float, inst.eR)),
                cR=list(map(float, inst.cR)), F=inst.F.tolist(), feasible=inst.feasible.tolist(), w=inst.w,
                s_pool=inst.s_pool, rho_max=inst.rho_max, f_a=inst.f_a, f_b=inst.f_b, beta0=rv.beta0, s=rv.s,
                beta_max=rv.beta_max, rho0=rv.rho0, m=rv.m, version=rv.version, r0=rv.r0, o=rv.o, lam=inst.lam,
                alpha=inst.alpha)


def raw_of(sset) -> dict:
    r = sset.raw
    out = dict(family=r["family"], U=r["U"].tolist(), weights=list(map(float, sset.weights)))
    if r["family"] == "probit":
        out.update(WA=r["WA"].tolist(), WB=r["WB"].tolist(), sd=float(r["sd"]))
    else:
        out.update(ZA=r["ZA"].tolist(), ZB=r["ZB"].tolist(), eAIp=list(map(float, r["eAIp"])),
                   eAp=list(map(float, r["eAp"])))
    return out
