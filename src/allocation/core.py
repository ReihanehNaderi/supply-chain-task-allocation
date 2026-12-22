"""Per-case formulas of the model of article Section 3 and online supplement S1: modes, escalation, reviewer, dilution, costs, CVaR.

All functions are vectorised over tasks. Nothing here reads data or draws random numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from . import M0, M1, M2A, M2B, M3, M4, NM


@dataclass(frozen=True)
class Reviewer:
    """The reviewer of M3 (the model of article Section 3 and online supplement S1).

    version "derived" (version 2, ADR 0015 amendment 1): r = (1 - min(1, m q)) delta, o = q delta.
    version "global" (version 1, the robustness case): r = r0 delta / delta(0), o constant.
    m_task: None (one m for every task) or a per-task tuple of m (ADR 0022, sensitivity case 12: m = 1
    for the tasks checked against a document).
    """
    version: str
    beta0: float
    s: float
    beta_max: float
    rho0: float
    m: float
    r0: float = 0.342
    o: float = 0.034
    m_task: tuple | None = None


def hardness(rv: Reviewer, n: int | None = None):
    """The reviewer's hardness factor per task: the scalar m, or the per-task m (shape (n)) when set.

    n: if given, always return an array of length n (the scalar broadcast)."""
    if rv.m_task is not None:
        m = np.asarray(rv.m_task, dtype=float)
        if n is not None and m.size != n:
            raise ValueError(f"m_task has {m.size} values for {n} tasks")
        return m
    return rv.m if n is None else np.full(n, float(rv.m))


def beta(rho, rv: Reviewer):
    """Deference beta(rho) = min(beta_max, beta0 + s max(0, rho - rho0)), defined for any load."""
    rho = np.asarray(rho, dtype=float)
    return np.minimum(rv.beta_max, rv.beta0 + rv.s * np.maximum(0.0, rho - rv.rho0))


def delta(rho, rv: Reviewer):
    """delta(rho) = 1 - beta(rho)."""
    return 1.0 - beta(rho, rv)


def breakpoints(rv: Reviewer, upper: float) -> list[float]:
    """Kinks of delta on [0, upper]: 0, rho0, the load where beta reaches beta_max, and upper."""
    pts = {0.0, float(upper)}
    if 0.0 < rv.rho0 < upper:
        pts.add(float(rv.rho0))
    if rv.s > 0 and rv.beta0 < rv.beta_max:
        cap = rv.rho0 + (rv.beta_max - rv.beta0) / rv.s
        if max(0.0, rv.rho0) < cap < upper:
            pts.add(float(cap))
    return sorted(pts)


def reviewer_r_o(q, d, rv: Reviewer, m=None):
    """Catch probability r and override probability o of M3 at review quality d = delta(rho).

    m: the hardness factor to use. None takes `hardness(rv)`, which is per task (aligned with the last
    axis of q) when rv.m_task is set; a caller passing q for a single task passes that task's m."""
    q = np.asarray(q, dtype=float)
    if rv.version == "derived":
        mm = hardness(rv) if m is None else m
        return (1.0 - np.minimum(1.0, mm * q)) * d, q * d
    if rv.version == "global":
        d0 = float(delta(0.0, rv))
        return np.full_like(q, rv.r0 * d / d0), np.full_like(q, rv.o)
    raise ValueError(f"unknown reviewer version {rv.version!r}")


def roc_catch(A, f: float):
    """Binormal ROC (ADR 0014): share t of AI errors escalated at false-escalation share f.

    t = Phi(a + Phi^-1(f)), a = sqrt(2) Phi^-1(A). A is floored at 0.5 (ADR 0020, decision 4) and
    capped at 0.999.
    """
    a = np.sqrt(2.0) * norm.ppf(np.clip(np.asarray(A, dtype=float), 0.5, 0.999))
    return norm.cdf(a + norm.ppf(f))


def escalation_share(e, t, f: float):
    """Escalation share s = e t + (1 - e) f."""
    return e * t + (1.0 - e) * f


def mode_errors(person, rule, ai, agent, t_a, s_a, t_b, s_b, phi, pi, q, d, rv: Reviewer):
    """Error probability per case of each mode, shape (..., n, 6) (the model of article Section 3 and online supplement S1).

    person: error of a person (manual work, exceptions, escalations, fallbacks);
    rule: error of a rule on covered cases; ai: error of the AI step; agent: agent error on
    completed cases; (t_a, s_a), (t_b, s_b): escalation catch and share of M2a and M2b;
    q: the reviewer's own error; d: review quality delta at the state's load.
    """
    person, rule, ai, agent = (np.asarray(v, dtype=float) for v in (person, rule, ai, agent))
    shape = np.broadcast(person, rule, ai, agent, phi, pi).shape
    out = np.zeros(shape + (NM,))
    out[..., M0] = person
    out[..., M1] = phi * rule + (1.0 - phi) * person
    out[..., M2A] = ai * (1.0 - t_a) + s_a * person
    out[..., M2B] = ai * (1.0 - t_b) + s_b * person
    r, o = reviewer_r_o(q, d, rv)
    out[..., M3] = ai * (1.0 - r) + (1.0 - ai) * o
    out[..., M4] = pi * agent + (1.0 - pi) * person
    return out


def mode_hours(h0, hR, phi, s_a, s_b, pi, mu):
    """Pool hours per case of each mode, shape (n, 6) (the model of article Section 3 and online supplement S1)."""
    n = len(h0)
    out = np.zeros((n, NM))
    out[:, M0] = h0
    out[:, M1] = (1.0 - phi) * h0
    out[:, M2A] = s_a * h0
    out[:, M2B] = s_b * h0
    out[:, M3] = hR
    out[:, M4] = (1.0 - pi) * h0 + mu
    return out


def mode_opcost(phi, cR, cAI, kappa):
    """Operating (non-human) cost per case of each mode, shape (n, 6)."""
    n = len(phi)
    out = np.zeros((n, NM))
    out[:, M1] = phi * cR
    out[:, M2A] = out[:, M2B] = out[:, M3] = cAI
    out[:, M4] = kappa * cAI
    return out


def fixed_costs(F, V, opcost, w, hours):
    """K_im = F_im + V_i (c_im + w h_im), shape (n, 6)."""
    return F + V[:, None] * (opcost + w * hours)


def cvar(losses, alpha: float, weights=None) -> float:
    """CVaR_alpha of a discrete loss distribution (Rockafellar & Uryasev 2002, Proposition 8).

    CVaR = zeta* + E[(L - zeta*)+] / (1 - alpha), with zeta* the alpha-quantile (VaR).
    """
    losses = np.asarray(losses, dtype=float)
    w = np.full(losses.size, 1.0 / losses.size) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(losses, kind="stable")
    z, p = losses[order], w[order]
    cum = np.cumsum(p)
    k = int(np.searchsorted(cum, alpha - 1e-12))
    k = min(k, z.size - 1)
    var = z[k]
    return float(var + np.dot(p, np.maximum(0.0, z - var)) / (1.0 - alpha))
