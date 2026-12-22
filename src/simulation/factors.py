"""The month's error probabilities of the AI step, the agent and people (the simulator specification in online supplement S4;
ADR 0021, decision 7; ADR 0015 amendment 2).

Every month draws one standard normal for the shared difficulty and one per model identity, in a fixed
layout (one plus the number of models), whatever the factor family:
- the shared difficulty is persistent: X_D,n = S40 X_D,n-1 + sqrt(1 - S40^2) xi_n, so its marginal stays N(0, 1);
- each model's factor X_S is drawn afresh every month; Jev's tasks use Jev's factor.

Probit family (base): W = sqrt(rho_D) X_D + sqrt((1 - rho_D) rho_S) X_S + drift, and the month's error is
p = Phi((Phi^-1(e) + W) / sigma), sigma = sqrt((1 - rho_D)(1 - rho_S)), whose mean over W is e when there is
no drift. Gamma family (sensitivity): D and S are the Gamma(mean 1) quantiles of Phi(X_D) and Phi(X_S)
(a Gaussian copula, which keeps the Gamma marginals of `allocation.scenarios` and carries S40), and
p = min(1, e' D S) with the mean-matched e'. AI drift shifts the latent index of the drifting model: W in the
probit family, X_S in the Gamma family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

from allocation.scenarios import mean_matched, probit_rate, reference_Z

from .config import SimConfig


@dataclass
class MonthRates:
    """Error probabilities of one month per task, with the factor values behind them."""
    p_ai: np.ndarray        # AI step error
    p_a: np.ndarray         # agent error on completed cases
    e_h: np.ndarray         # human error (constant unless human_D)
    x_d: float = 0.0        # the shared difficulty
    index_step: np.ndarray | None = None    # latent index of the AI step (W, probit) or Z (Gamma)


def fixed_rates(inst, p_ai=None, p_a=None, e_h=None) -> MonthRates:
    """A month with given probabilities (the base values unless given), for the check V4."""
    n = inst.n
    as_arr = lambda v, base: np.asarray(base if v is None else v, dtype=float) * np.ones(n)   # noqa: E731
    return MonthRates(p_ai=as_arr(p_ai, inst.eAI), p_a=as_arr(p_a, inst.eA), e_h=as_arr(e_h, inst.eH))


def _gamma_q(u: np.ndarray, var: float) -> np.ndarray:
    if var <= 0:
        return np.ones_like(u)
    return gamma_dist.ppf(np.clip(u, 1e-15, 1.0 - 1e-15), a=1.0 / var, scale=var)


class Factors:
    """Monthly common factors of one replication."""

    def __init__(self, inst, cfg: SimConfig, rng: np.random.Generator, human_D: bool | None = None):
        self.inst = inst
        self.rng = rng
        self.persist = float(cfg["factor_persistence"])
        if not 0.0 <= self.persist < 1.0:
            raise ValueError("factor persistence must be in [0, 1)")
        self.human_D = cfg.human_D if human_D is None else human_D
        self.models = sorted(set(inst.step_model) | set(inst.agent_model))
        self.x_d = None
        if inst.family == "gamma":
            ref = reference_Z(inst.var_D, inst.var_S)
            self.eAIp = np.array([mean_matched(e, ref) for e in inst.eAI])
            self.eAp = np.array([mean_matched(e, ref) for e in inst.eA])
            refD = reference_Z(inst.var_D, 0.0)
            self.eHp = np.array([mean_matched(e, refD) for e in inst.eH])
        elif inst.family != "probit":
            raise ValueError(f"unknown factor family {inst.family!r}")

    def next_month(self, drift: dict | None = None) -> MonthRates:
        """Draw the next month. drift: {model identity: shift of its latent index} (AI drift scenario)."""
        drift = drift or {}
        xi = self.rng.standard_normal(1 + len(self.models))
        if self.x_d is None:
            self.x_d = float(xi[0])
        else:
            self.x_d = self.persist * self.x_d + np.sqrt(1.0 - self.persist ** 2) * float(xi[0])
        xs = {m: float(xi[1 + j]) for j, m in enumerate(self.models)}
        inst = self.inst
        step = np.array([xs[m] for m in inst.step_model])
        agent = np.array([xs[m] for m in inst.agent_model])
        sh_step = np.array([drift.get(m, 0.0) for m in inst.step_model])
        sh_agent = np.array([drift.get(m, 0.0) for m in inst.agent_model])
        if inst.family == "probit":
            bD, bS = np.sqrt(inst.rho_D), np.sqrt((1.0 - inst.rho_D) * inst.rho_S)
            sd = float(np.sqrt((1.0 - inst.rho_D) * (1.0 - inst.rho_S)))
            W_step = bD * self.x_d + bS * step + sh_step
            W_agent = bD * self.x_d + bS * agent + sh_agent
            p_ai = probit_rate(inst.eAI, W_step, sd)
            p_a = probit_rate(inst.eA, W_agent, sd)
            e_h = (probit_rate(inst.eH, bD * self.x_d, float(np.sqrt(1.0 - inst.rho_D))) if self.human_D
                   else inst.eH.astype(float).copy())
            return MonthRates(p_ai=p_ai, p_a=p_a, e_h=e_h, x_d=self.x_d, index_step=W_step)
        D = float(_gamma_q(norm.cdf(np.array([self.x_d])), inst.var_D)[0])
        S_step = _gamma_q(norm.cdf(step + sh_step), inst.var_S)
        S_agent = _gamma_q(norm.cdf(agent + sh_agent), inst.var_S)
        p_ai = np.minimum(1.0, self.eAIp * D * S_step)
        p_a = np.minimum(1.0, self.eAp * D * S_agent)
        e_h = np.minimum(1.0, self.eHp * D) if self.human_D else inst.eH.astype(float).copy()
        return MonthRates(p_ai=p_ai, p_a=p_a, e_h=e_h, x_d=self.x_d, index_step=D * S_step)
