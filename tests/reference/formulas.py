"""Per-task formulas of the model of article Section 3 and online supplement S1, written independently of src/allocation (no import of it).

par: dict with arrays V, L, P, phi, eH, h0, hR, mu, eAI, A, cAI, pi, eA, kappa, eR, cR, F (n x 6),
feasible (n x 6) and scalars w, s_pool, rho_max, f_a, f_b, beta0, s, beta_max, rho0, m, version, r0,
o, lam, alpha.
raw: dict with family ("probit" or "gamma"), U (Q x n) and weights (Q); for probit WA, WB (Q x n) and
sd; for gamma ZA, ZB (Q x n) and the mean-matched eAIp, eAp (n).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom, norm

MODE_NAMES = ["M0", "M1", "M2a", "M2b", "M3", "M4"]


def effective_loss(par) -> np.ndarray:
    """L~ = L + P L~  (the model of article Section 3 and online supplement S1)."""
    n = len(par["L"])
    return np.linalg.inv(np.eye(n) - np.asarray(par["P"])) @ np.asarray(par["L"])


def pool_hours(par) -> float:
    return par["s_pool"] * sum(par["V"][i] * par["h0"][i] for i in range(len(par["V"])))


def review_quality(par, rho: float) -> float:
    """delta = 1 - beta, beta = min(beta_max, beta0 + s max(0, rho - rho0))  (§4)."""
    b = min(par["beta_max"], par["beta0"] + par["s"] * max(0.0, rho - par["rho0"]))
    return 1.0 - b


def catch_share(A: float, f: float) -> float:
    """Binormal ROC: t = Phi(sqrt(2) Phi^-1(A) + Phi^-1(f)), A floored at 0.5 (ADR 0020)."""
    A = min(max(A, 0.5), 0.999)
    return float(norm.cdf(math.sqrt(2.0) * norm.ppf(A) + norm.ppf(f)))


def case_error(par, i: int, mode: str, ai: float, agent: float) -> float:
    """Error probability per case of task i in a mode other than M3, at AI error `ai`."""
    eH, phi = par["eH"][i], par["phi"][i]
    if mode == "M0":
        return eH
    if mode == "M1":
        return phi * par["eR"][i] + (1 - phi) * eH
    if mode in ("M2a", "M2b"):
        f = par["f_a"] if mode == "M2a" else par["f_b"]
        t = catch_share(par["A"][i], f)
        s = ai * t + (1 - ai) * f
        return ai * (1 - t) + s * eH
    if mode == "M4":
        return par["pi"][i] * agent + (1 - par["pi"][i]) * eH
    raise ValueError(mode)


def case_hours(par, i: int, mode: str) -> float:
    h0 = par["h0"][i]
    if mode == "M0":
        return h0
    if mode == "M1":
        return (1 - par["phi"][i]) * h0
    if mode in ("M2a", "M2b"):
        f = par["f_a"] if mode == "M2a" else par["f_b"]
        t = catch_share(par["A"][i], f)
        e = par["eAI"][i]
        return (e * t + (1 - e) * f) * h0
    if mode == "M3":
        return par["hR"][i]
    return (1 - par["pi"][i]) * h0 + par["mu"][i]


def case_opcost(par, i: int, mode: str) -> float:
    if mode == "M0":
        return 0.0
    if mode == "M1":
        return par["phi"][i] * par["cR"][i]
    if mode == "M4":
        return par["kappa"][i] * par["cAI"][i]
    return par["cAI"][i]


def fixed_cost(par, i: int, mode: str) -> float:
    m = MODE_NAMES.index(mode)
    return par["F"][i][m] + par["V"][i] * (case_opcost(par, i, mode) + par["w"] * case_hours(par, i, mode))


def _probit(e: float, w: float, sd: float) -> float:
    """Period error probability of the probit model (ADR 0015 amendment 2): Phi((Phi^-1(e) + w) / sd)."""
    if e <= 0.0:
        return 0.0
    if e >= 1.0:
        return 1.0
    a = float(norm.ppf(e))
    if sd <= 1e-12:
        return 1.0 if a + w > 0 else 0.0
    return float(norm.cdf((a + w) / sd))


def ai_error(par, raw, k: int, i: int) -> float:
    if raw["family"] == "probit":
        return _probit(par["eAI"][i], raw["WA"][k][i], raw["sd"])
    return min(1.0, raw["eAIp"][i] * raw["ZA"][k][i])


def agent_error(par, raw, k: int, i: int) -> float:
    if raw["family"] == "probit":
        return _probit(par["eA"][i], raw["WB"][k][i], raw["sd"])
    return min(1.0, raw["eAp"][i] * raw["ZB"][k][i])


def realised_share(V: int, u: float, p: float) -> float:
    return float(binom.ppf(u, V, min(max(p, 0.0), 1.0))) / V


def scenario_task_loss(par, raw, Lt, k: int, i: int, mode: str, d: float) -> float:
    """Loss of task i in scenario k (V L~ times the realised error share; M3 with the reviewer)."""
    V = int(par["V"][i])
    ai = ai_error(par, raw, k, i)
    agent = agent_error(par, raw, k, i)
    u = raw["U"][k][i]
    if mode != "M3":
        return V * Lt[i] * realised_share(V, u, case_error(par, i, mode, ai, agent))
    a = realised_share(V, u, ai)
    q = par["eH"][i]
    if par["version"] == "derived":
        r, o = (1 - min(1.0, par["m"] * q)) * d, q * d
    else:
        d0 = review_quality(par, 0.0)
        r, o = par["r0"] * d / d0, par["o"]
    return V * Lt[i] * (a * (1 - r) + (1 - a) * o)


def cvar_by_minimisation(losses, weights, alpha: float) -> float:
    """min over zeta of zeta + E[(L - zeta)+]/(1 - alpha), searched over the loss values."""
    losses = np.asarray(losses, dtype=float)
    weights = np.asarray(weights, dtype=float)
    excess = np.maximum(0.0, losses[None, :] - losses[:, None]) @ weights   # one row per candidate zeta
    return float(np.min(losses + excess / (1 - alpha)))


def objective(par, raw, modes) -> dict:
    """True objective of an assignment (modes: list of mode names)."""
    n = len(par["V"])
    Lt = effective_loss(par)
    H = pool_hours(par)
    rho = sum(par["V"][i] * case_hours(par, i, modes[i]) for i in range(n)) / H
    d = review_quality(par, rho)
    Q = len(raw["weights"])
    losses = np.array([sum(scenario_task_loss(par, raw, Lt, k, i, modes[i], d) for i in range(n)) for k in range(Q)])
    K = sum(fixed_cost(par, i, modes[i]) for i in range(n))
    E = float(np.dot(raw["weights"], losses))
    C = cvar_by_minimisation(losses, raw["weights"], par["alpha"])
    return dict(objective=K + E + par["lam"] * C, rho=rho, losses=losses)
