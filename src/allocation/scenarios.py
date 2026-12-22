"""Scenario sets: common factors, mean-matched truncation, exact binomial noise, episode months.

the model of article Section 3 and online supplement S1; ADR 0020, decisions 4-6. A scenario set holds, per scenario k,
the loss coefficients of every task and mode, so that the loss of any assignment x is linear:

  loss_k(x) = sum_i [ base[k, i, m_i]                          if m_i != M3
                      m3x[k, i] + m3u[k, i] * delta^{s_k}      if m_i == M3 ],

with delta^{s} the review quality at the load of state s (0 = normal, j = month j of an episode).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom, norm

from . import M3
from .core import delta, escalation_share, hardness, mode_errors, roc_catch
from .regime import episode_months

REF_SEED = 20261119
REF_SIZE = 200_000
_REF: dict = {}


@dataclass
class ScenarioSet:
    weights: np.ndarray    # (Q), sums to 1
    state: np.ndarray      # (Q), 0 normal, j episode month
    hours: np.ndarray      # (S, n, 6), pool hours per case by state
    upper: np.ndarray      # (S), upper end of the load range of each state (state 0: rho_max)
    base: np.ndarray       # (Q, n, 6), loss of a non-M3 mode; the M3 column is 0
    m3x: np.ndarray        # (Q, n)
    m3u: np.ndarray        # (Q, n)
    seed: int
    kind: str
    diag: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)   # the random primitives, for the independent references

    @property
    def size(self) -> int:
        return self.weights.size


def gamma_mean1(rng, var: float, size: int) -> np.ndarray:
    """Gamma draws with mean 1 and the given variance; a variance of 0 gives the constant 1."""
    if var <= 0:
        return np.ones(size)
    return rng.gamma(1.0 / var, var, size)


def reference_Z(var_D: float, var_S: float) -> np.ndarray:
    """A fixed, seeded, sorted reference sample of Z = D * S (ADR 0020, decision 5)."""
    key = (float(var_D), float(var_S))
    if key not in _REF:
        rng = np.random.default_rng(REF_SEED)
        z = np.sort(gamma_mean1(rng, var_D, REF_SIZE) * gamma_mean1(rng, var_S, REF_SIZE))
        _REF[key] = (z, np.concatenate([[0.0], np.cumsum(z)]))
    return _REF[key]


def truncated_mean(x: float, ref) -> float:
    """mean(min(1, x Z)) on the reference sample, in O(log N) with prefix sums."""
    z, cs = ref
    if x <= 0:
        return 0.0
    k = int(np.searchsorted(z, 1.0 / x, side="left"))   # z[:k] < 1/x
    return float((x * cs[k] + (z.size - k)) / z.size)


def mean_matched(e: float, ref) -> float:
    """e' with mean(min(1, e' Z)) = e (mean-matched truncation)."""
    e = float(e)
    z, _ = ref
    if e <= 0.0:
        return 0.0
    if z[0] == z[-1] == 1.0:
        return e
    lo, hi = e, 1.0 / z[0] if z[0] > 0 else 1e12
    if e >= 1.0:
        return hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if truncated_mean(mid, ref) < e:
            lo = mid
        else:
            hi = mid
    return hi


def probit_rate(e, W, sd):
    """Period error probability of the probit model: Phi((Phi^-1(e) + W) / sd); its mean over W is e."""
    a = norm.ppf(np.clip(np.asarray(e, dtype=float), 0.0, 1.0))
    if sd <= 1e-12:
        return (a + W > 0).astype(float)
    return norm.cdf((a + W) / sd)


def _binom_share(U, V, p):
    return binom.ppf(U, V, np.clip(p, 0.0, 1.0)) / V


def draw(inst, q: int, seed: int, kind: str = "planning", independent: bool = False,
         agent_independent: bool = False, human_D: bool = False) -> ScenarioSet:
    """Draw a scenario set.

    independent: no common factors (P8-c planning). agent_independent: the agent's model has its own
    factor (vendor bound of P-iii). human_D: human errors also load on the shared difficulty
    (sensitivity). The family is the instance's: probit (base) or gamma (sensitivity).
    """
    rng = np.random.default_rng(seed)
    n, V = inst.n, inst.V
    reg = inst.regime
    months = episode_months(inst)
    J = len(months)
    p_ep = reg.p if J else 0.0
    q_s = reg.q_s if J else 0
    Q = q + J * q_s
    state = np.concatenate([np.zeros(q, dtype=int), np.repeat(np.arange(1, J + 1), q_s)])
    weights = np.concatenate([np.full(q, (1.0 - J * p_ep) / q), np.full(J * q_s, p_ep / max(q_s, 1))])

    agent_key = [("agent:" + m) if agent_independent else m for m in inst.agent_model]
    models = sorted(set(inst.step_model) | set(agent_key))
    if inst.family == "gamma":
        # sensitivity family: p = min(1, e' Z), Z = D S, with mean-matched truncation (ADR 0020, decision 5)
        var_D, var_S = (0.0, 0.0) if independent else (inst.var_D, inst.var_S)
        D = gamma_mean1(rng, var_D, Q)
        S = {m: gamma_mean1(rng, var_S, Q) for m in models}
        U = np.clip(rng.random((Q, n)), 1e-15, 1.0 - 1e-15)
        ref = reference_Z(var_D, var_S)
        eAIp = np.array([mean_matched(e, ref) for e in inst.eAI])
        eAp = np.array([mean_matched(e, ref) for e in inst.eA])
        ZA = D[:, None] * np.column_stack([S[m] for m in inst.step_model])
        ZB = D[:, None] * np.column_stack([S[m] for m in agent_key])
        eAI_k = np.minimum(1.0, eAIp * ZA)
        eA_k = np.minimum(1.0, eAp * ZB)
        if human_D:
            refD = reference_Z(var_D, 0.0)
            eHp = np.array([mean_matched(e, refD) for e in inst.eH])
            eH_k = np.minimum(1.0, eHp * D[:, None])
        else:
            eH_k = np.broadcast_to(inst.eH, (Q, n))
        raw = dict(family="gamma", D=D, ZA=ZA, ZB=ZB, U=U, eAIp=eAIp, eAp=eAp, human_D=human_D)
        top = (eAIp * ZA >= 1.0)
        diag = dict(e_ratio_max=float(np.max(eAIp[inst.eAI > 0] / inst.eAI[inst.eAI > 0])) if (inst.eAI > 0).any()
                    else 1.0, top_share_max=float(top.mean(axis=0).max()) if n else 0.0)
    else:
        # base family: one-factor probit (threshold) model (ADR 0015 amendment 2)
        rho_D, rho_S = (0.0, 0.0) if independent else (inst.rho_D, inst.rho_S)
        XD = rng.standard_normal(Q)
        XS = {m: rng.standard_normal(Q) for m in models}
        U = np.clip(rng.random((Q, n)), 1e-15, 1.0 - 1e-15)
        bD, bS = np.sqrt(rho_D), np.sqrt((1.0 - rho_D) * rho_S)
        sd = np.sqrt((1.0 - rho_D) * (1.0 - rho_S))
        WA = bD * XD[:, None] + bS * np.column_stack([XS[m] for m in inst.step_model])
        WB = bD * XD[:, None] + bS * np.column_stack([XS[m] for m in agent_key])
        eAI_k = probit_rate(inst.eAI, WA, sd)
        eA_k = probit_rate(inst.eA, WB, sd)
        if human_D:
            eH_k = probit_rate(inst.eH, bD * XD[:, None], np.sqrt(1.0 - rho_D))
        else:
            eH_k = np.broadcast_to(inst.eH, (Q, n))
        raw = dict(family="probit", XD=XD, WA=WA, WB=WB, sd=float(sd), U=U, rho_D=rho_D, rho_S=rho_S,
                   human_D=human_D)
        diag = dict(e_ratio_max=1.0, top_share_max=float((eAI_k >= 0.99).mean(axis=0).max()) if n else 0.0)

    t_a, t_b = roc_catch(inst.A, inst.f_a), roc_catch(inst.A, inst.f_b)
    s_a, s_b = escalation_share(eAI_k, t_a, inst.f_a), escalation_share(eAI_k, t_b, inst.f_b)
    p = mode_errors(eH_k, inst.eR, eAI_k, eA_k, t_a, s_a, t_b, s_b, inst.phi, inst.pi, eH_k, 1.0, inst.rv)
    shares = _binom_share(U[:, :, None], V[None, :, None], p)
    a = _binom_share(U, V[None, :], eAI_k)

    VLt = V * inst.Lt
    rv = inst.rv
    qrev = eH_k

    def m3_coef(a_, q_, m_=None):
        """m_: the hardness of the tasks in q_ (None: all tasks, or the scalar m)."""
        if rv.version == "derived":
            mm = hardness(rv) if m_ is None else m_
            return a_, (1.0 - a_) * q_ - a_ * (1.0 - np.minimum(1.0, mm * q_))
        d0 = float(delta(0.0, rv))
        return a_ + (1.0 - a_) * rv.o, -a_ * rv.r0 / d0

    cx, cu = m3_coef(a, qrev)
    base = VLt[None, :, None] * shares
    m3x = VLt[None, :] * cx
    m3u = VLt[None, :] * cu

    hours = [inst.hours]
    for mo in months:
        rows = state == mo.j
        ex = reg.exposed
        chi = reg.chi
        scale = (1.0 + reg.eta) * VLt[ex]
        base[np.ix_(rows, ex)] = scale[None, :, None] * ((1 - chi) * shares[np.ix_(rows, ex)]
                                                        + chi * mo.aff_err[ex][None, :, :])
        ax = np.zeros(ex.sum())
        au = np.zeros(ex.sum())
        m_ex = hardness(rv, inst.n)[ex] if rv.m_task is not None else None    # the exposed tasks' own m
        for length, a_seg, q_seg in mo.aff_m3:
            sx, su = m3_coef(a_seg[ex], q_seg[ex], m_ex)
            ax += length * sx
            au += length * su
        cxr, cur = cx[np.ix_(rows, ex)], cu[np.ix_(rows, ex)]
        m3x[np.ix_(rows, ex)] = scale[None, :] * ((1 - chi) * cxr + chi * ax[None, :])
        m3u[np.ix_(rows, ex)] = scale[None, :] * ((1 - chi) * cur + chi * au[None, :])
        hours.append(mo.hours)
    base[:, :, M3] = 0.0
    hours = np.stack(hours)
    upper = [inst.rho_max]
    for h in hours[1:]:
        worst = np.where(inst.feasible, V[:, None] * h, 0.0).max(axis=1).sum() / inst.H
        upper.append(max(inst.rho_max, float(worst)))

    return ScenarioSet(weights=weights, state=state, hours=hours, upper=np.array(upper), base=base, m3x=m3x,
                       m3u=m3u, seed=seed, kind=kind, diag=diag, raw=raw)


def planning(inst, q: int = 1000, seed: int = 1, **kw) -> ScenarioSet:
    return draw(inst, q, seed, "planning", **kw)


def evaluation(inst, q: int = 10_000, seed: int = 2, **kw) -> ScenarioSet:
    return draw(inst, q, seed, "evaluation", **kw)
