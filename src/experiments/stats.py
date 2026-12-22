"""The statistics of the Stage 9 analysis, fixed before any data (ADR 0022, decisions 1, 3, 6 and 11).

- J_sim = mean C_t + lambda CVaR_alpha(Lambda_t) over the measured months of all replications (ADR 0021,
  decision 10), with lambda = 1 and alpha = 0.95.
- Paired bootstrap over replications: one matrix of replication indices is shared by every group of a
  comparison (common random numbers); the jackknife leaves one replication out.
- Reported intervals: 95% BCa with B = 10,000 (D4), computed as scipy.stats.bootstrap does (Efron &
  Tibshirani 1993, 14.3 and 15.4). The seed rule: percentile half-widths with B = 2,000 (decision 11).
- Tests: one-sided bootstrap p = (1 + #{theta*_b on the wrong side}) / (B + 1); Holm at a one-sided 0.025;
  intersection-union over the parts of a hypothesis (largest p) (decision 1, review item 14).
- Regressions over design points: OLS with an intercept; bootstrap clustered by point, BCa acceleration from
  the jackknife over points.
- Practical equivalence: +-1% (D3).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

ALPHA_CVAR = 0.95
LAM = 1.0
B_REPORT = 10_000
B_RULE = 2_000
ANALYSIS_SEED = 20261123
SESOI = 0.01
HOLM_ALPHA = 0.025
LEVEL = 0.95
CHUNK_CELLS = 20_000_000       # elements per chunk of a bootstrap (memory)


# ---- J_sim ------------------------------------------------------------------------------------------------
def cvar_index(n: int, alpha: float = ALPHA_CVAR) -> int:
    """The VaR index of an equally weighted sample of n, as `allocation.core.cvar` finds it."""
    cum = np.cumsum(np.full(n, 1.0 / n))
    return min(int(np.searchsorted(cum, alpha - 1e-12)), n - 1)


def cvar_rows(L, alpha: float = ALPHA_CVAR) -> np.ndarray:
    """CVaR_alpha of each row of a (B, n) array of equally weighted losses (Rockafellar & Uryasev 2002,
    Proposition 8; the definition of `allocation.core.cvar`)."""
    L = np.atleast_2d(np.asarray(L, dtype=float))
    k = cvar_index(L.shape[1], alpha)
    var = np.partition(L, k, axis=1)[:, k]
    return var + np.maximum(0.0, L - var[:, None]).mean(axis=1) / (1.0 - alpha)


def J(C, Lam, lam: float = LAM, alpha: float = ALPHA_CVAR) -> float:
    """J_sim of one group: C and Lam are (R, M) arrays of the measured months."""
    C, Lam = np.asarray(C, dtype=float), np.asarray(Lam, dtype=float)
    return float(C.mean() + lam * cvar_rows(Lam.reshape(1, -1), alpha)[0])


def J_resampled(C, Lam, idx, lam: float = LAM, alpha: float = ALPHA_CVAR) -> np.ndarray:
    """J_sim for every row of a (B, k) matrix of replication indices, vectorised in chunks."""
    C, Lam = np.asarray(C, dtype=float), np.asarray(Lam, dtype=float)
    idx = np.asarray(idx)
    Bn, k = idx.shape
    M = C.shape[1]
    out = np.empty(Bn)
    step = max(1, CHUNK_CELLS // max(1, k * M))
    for s in range(0, Bn, step):
        ix = idx[s:s + step]
        out[s:s + step] = C[ix].mean(axis=(1, 2)) + lam * cvar_rows(Lam[ix].reshape(ix.shape[0], k * M), alpha)
    return out


class Resampler:
    """One bootstrap index matrix (B, R) and the jackknife (R, R - 1), shared by every group of a comparison."""

    def __init__(self, R: int, B: int = B_REPORT, seed: int = ANALYSIS_SEED):
        rng = np.random.default_rng([seed, R, B])
        self.R, self.B = R, B
        self.idx = rng.integers(0, R, size=(B, R))
        self.jack = np.array([np.delete(np.arange(R), i) for i in range(R)]) if R > 1 else np.zeros((1, 0), int)

    def J(self, C, Lam, lam: float = LAM, alpha: float = ALPHA_CVAR) -> tuple:
        """(estimate, bootstrap vector (B,), jackknife vector (R,)) of J_sim."""
        est = J(C, Lam, lam, alpha)
        boot = J_resampled(C, Lam, self.idx, lam, alpha)
        jack = J_resampled(C, Lam, self.jack, lam, alpha) if self.R > 1 else np.array([est])
        return est, boot, jack

    def mean(self, x) -> tuple:
        """(estimate, bootstrap, jackknife) of the mean of a per-replication quantity x (R,)."""
        x = np.asarray(x, dtype=float)
        return float(x.mean()), x[self.idx].mean(axis=1), (x[self.jack].mean(axis=1) if self.R > 1
                                                           else np.array([x.mean()]))


# ---- intervals and tests ----------------------------------------------------------------------------------
def percentile(boot, level: float = LEVEL) -> tuple:
    a = (1.0 - level) / 2.0
    lo, hi = np.percentile(np.asarray(boot, dtype=float), [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)


def bca(theta: float, boot, jack, level: float = LEVEL) -> tuple:
    """The BCa interval (as scipy.stats.bootstrap computes it from the same resamples)."""
    boot = np.asarray(boot, dtype=float)
    jack = np.asarray(jack, dtype=float)
    if not np.isfinite(theta) or not np.isfinite(boot).all():
        return float("nan"), float("nan")
    if boot.std() == 0.0:
        return float(theta), float(theta)
    pct = ((boot < theta).sum() + (boot <= theta).sum()) / (2.0 * boot.size)
    if pct <= 0.0 or pct >= 1.0:                       # the estimate outside the bootstrap distribution
        return percentile(boot, level)
    z0 = float(ndtri(pct))
    n = jack.size
    if n > 1:
        U = (n - 1) * (jack.mean() - jack)
        den = float(np.sum(U ** 2) / n ** 2)
        a = float(np.sum(U ** 3) / n ** 3) / (6.0 * den ** 1.5) if den > 0 else 0.0
    else:
        a = 0.0
    alpha = (1.0 - level) / 2.0
    out = []
    for z in (float(ndtri(alpha)), float(ndtri(1.0 - alpha))):
        num = z0 + z
        out.append(float(ndtr(z0 + num / (1.0 - a * num))))
    lo, hi = np.percentile(boot, [100 * out[0], 100 * out[1]])
    return float(lo), float(hi)


def p_one_sided(boot, direction: str) -> float:
    """p of a directional hypothesis: '+' (theta > 0) or '-' (theta < 0)."""
    boot = np.asarray(boot, dtype=float)
    wrong = (boot <= 0.0) if direction == "+" else (boot >= 0.0)
    return float((1 + np.count_nonzero(wrong)) / (boot.size + 1))


def holm(pvals: dict, alpha: float = HOLM_ALPHA) -> dict:
    """Holm's step-down: {name: (adjusted p, rejected)}."""
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(names)
    out, running = {}, 0.0
    for j, k in enumerate(names):
        adj = min(1.0, (m - j) * pvals[k])
        running = max(running, adj)
        out[k] = (running, running <= alpha)
    return out


def iut(pvals) -> float:
    """Intersection-union: a hypothesis with several parts holds only if every part does (largest p)."""
    return float(max(pvals))


def classify(lo: float, hi: float, sesoi: float = SESOI) -> str:
    """A difference P8 - benchmark (negative = P8 better) against the region of practical equivalence."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "undefined"
    if hi < -sesoi:
        return "better"
    if lo > sesoi:
        return "worse"
    if lo >= -sesoi and hi <= sesoi:
        return "equivalent"
    return "inconclusive"


# ---- regressions over design points --------------------------------------------------------------------------
def ols(X, y) -> np.ndarray:
    """OLS coefficients with an intercept first."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, dtype=float)])
    return np.linalg.lstsq(X, np.asarray(y, dtype=float), rcond=None)[0]


def zscore(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def cluster_boot(n: int, stat, B: int = B_REPORT, seed: int = ANALYSIS_SEED) -> tuple:
    """Bootstrap over n design points. stat(indices) returns a vector. Returns (estimate, boot (B, k),
    jackknife (n, k))."""
    rng = np.random.default_rng([seed, n, B, 7])
    est = np.asarray(stat(np.arange(n)), dtype=float)
    boot = np.empty((B, est.size))
    for b in range(B):
        boot[b] = stat(rng.integers(0, n, n))
    jack = np.array([stat(np.delete(np.arange(n), i)) for i in range(n)], dtype=float)
    return est, boot, jack


def summarise_coef(est, boot, jack, j: int, direction: str, level: float = LEVEL) -> dict:
    lo, hi = bca(float(est[j]), boot[:, j], jack[:, j], level)
    return dict(estimate=float(est[j]), lo=lo, hi=hi, p=p_one_sided(boot[:, j], direction), direction=direction)
