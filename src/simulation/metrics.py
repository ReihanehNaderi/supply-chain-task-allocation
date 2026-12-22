"""Measures of a run, fixed before any run (the simulator specification in online supplement S4; ADR 0021, decision 11).

Every measure uses the measured months only (the warm-up is discarded). Monthly totals and losses are
pooled over replications for J_sim and the CVaR.
- C_n: the monthly total cost of the policy chain; Lambda_n = C_n - C_n of the paired error-free chain.
- J_sim = mean C_n + lambda CVaR_alpha(Lambda_n) (decision 10), with `allocation.core.cvar`.
- omega_2(k, f) = CV(weekly orders placed by k for f) / CV(weekly demand received by k for f), T = one week
  (Fransoo & Wouters 2000, p. 81); the demand received by E1 is end-customer demand, by E2 and E3 the orders
  released to them by the order gate of the echelon below. omega_4(k) uses the sums over families.
"""

from __future__ import annotations

import numpy as np

from allocation import M3, M4
from allocation.core import cvar

from .inventory import E1, ECHELONS


def _as_list(results) -> list:
    return list(results) if isinstance(results, (list, tuple)) else [results]


def measured_weeks(res) -> np.ndarray:
    wpm = res.demand.shape[0] // res.months
    return np.repeat(res.measured, wpm)


def total_cost(res, variant: str = "all", basis: str = "base") -> np.ndarray:
    """C_n over the measured months, under a cost basis ("base" or "L"; ADR 0021)."""
    return res.total(variant, basis)[res.measured]


def loss(res, variant: str = "all", base: str = "none", basis: str = "base") -> np.ndarray:
    """Lambda_n = C_n(variant) - C_n(base) over the measured months, under a cost basis."""
    return (res.total(variant, basis) - res.total(base, basis))[res.measured]


def j_sim(results, lam: float, alpha: float, variant: str = "all", base: str = "none", basis: str = "base") -> dict:
    res = _as_list(results)
    C = np.concatenate([total_cost(r, variant, basis) for r in res])
    Lam = np.concatenate([loss(r, variant, base, basis) for r in res])
    tail = cvar(Lam, alpha)
    return dict(mean_cost=float(C.mean()), cvar_loss=float(tail), J=float(C.mean() + lam * tail), months=int(C.size))


def cost_cvar(results, alpha: float = 0.95, variant: str = "all", basis: str = "base") -> float:
    """CVaR of the monthly total cost."""
    return float(cvar(np.concatenate([total_cost(r, variant, basis) for r in _as_list(results)]), alpha))


def fill_rate(res, variant: str = "all") -> float:
    """Share of end-customer demand served on the day of demand, measured weeks."""
    mw = measured_weeks(res)
    d = res.demand[mw].sum()
    return float(res.chains[variant].served[mw].sum() / d) if d > 0 else float("nan")


def _cv(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = x.mean(axis=axis)
    s = x.std(axis=axis, ddof=1)
    return np.where(m > 0, s / np.where(m > 0, m, 1.0), np.nan)


def omega(res, variant: str = "all") -> dict:
    """omega_2 (3, F) per echelon and family and omega_4 (3) on the sums over families."""
    mw = measured_weeks(res)
    rec = res.chains[variant]
    orders = rec.orders[mw]                       # (W, 3, F)
    received = rec.received[mw].copy()
    received[:, E1, :] = res.demand[mw]
    w2 = _cv(orders) / _cv(received)
    w4 = _cv(orders.sum(axis=2)) / _cv(received.sum(axis=2))
    return dict(omega2=w2, omega4=w4)


def error_bullwhip(res, variant: str = "all", base: str = "none") -> dict:
    """The error-caused bullwhip: omega minus omega of the paired error-free chain."""
    a, b = omega(res, variant), omega(res, base)
    return dict(omega2=a["omega2"] - b["omega2"], omega4=a["omega4"] - b["omega4"])


def truncation_share(res, variant: str = "all") -> np.ndarray:
    """Share of measured weeks in which truncation binds, per echelon and family."""
    return res.chains[variant].trunc[measured_weeks(res)].mean(axis=0)


def _measured_days(res, pool: dict) -> np.ndarray:
    dpm = pool["capacity"].size // res.months
    return np.repeat(res.measured, dpm)


def utilisation(res) -> list:
    """Realised mean pool utilisation per pool: hours arrived over capacity, measured days (H5)."""
    out = []
    for p in res.pools:
        md = _measured_days(res, p)
        cap = p["capacity"][md].sum()
        out.append(float(p["arrived"][md].sum() / cap) if cap > 0 else float("inf"))
    return out


def pool_hours(res) -> dict:
    m = res.measured
    return dict(regular=float(res.hours_regular[m].sum()), overtime=float(res.hours_overtime[m].sum()))


def per_task(res, name: str) -> np.ndarray:
    """A case-layer count per task over the measured months (e.g. 'escalated', 'arrivals')."""
    return res.stats[name][res.measured].sum(axis=0)


def delays(res) -> dict:
    """Mean and 95th percentile of the days from arrival to completion of each task's pool cases."""
    n = res.pool_of_task.size
    mean, p95 = np.full(n, np.nan), np.full(n, np.nan)
    for p in res.pools:
        h = p["delay_hist_measured"]
        d = np.arange(h.shape[1])
        for i in p["tasks"]:
            tot = h[i].sum()
            if tot > 0:
                mean[i] = (d * h[i]).sum() / tot
                p95[i] = d[np.searchsorted(np.cumsum(h[i]) / tot, 0.95 - 1e-12)]
    return dict(mean=mean, p95=p95)


def review_quality(res) -> dict:
    """delta_t and the M3 catch and override rates, in normal and in episode months (P-v)."""
    out = {}
    for label, months in (("normal", res.measured & ~res.episode_month), ("episode", res.measured & res.episode_month)):
        if not months.any():
            out[label] = dict(delta=float("nan"), catch=float("nan"), override=float("nan"))
            continue
        ds = []
        for p in res.pools:
            dpm = p["delta"].size // res.months
            ds.append(p["delta"][np.repeat(months, dpm)])
        st = {k: res.stats[k][months].sum() for k in ("m3_wrong", "m3_caught", "m3_correct", "m3_overridden")}
        out[label] = dict(delta=float(np.concatenate(ds).mean()),
                          catch=float(st["m3_caught"] / st["m3_wrong"]) if st["m3_wrong"] else float("nan"),
                          override=float(st["m3_overridden"] / st["m3_correct"]) if st["m3_correct"] else float("nan"))
    return out


def event_stats(res, variant: str = "all") -> dict:
    """Per task over the measured months: direct event cost, effective errors, and the cost per error."""
    rec, m = res.chains[variant], res.measured
    cost = rec.event_cost_task[m].sum(axis=0)
    count = rec.event_count_task[m].sum(axis=0)
    return dict(cost=cost, count=count, per_error=np.where(count > 0, cost / np.where(count > 0, count, 1), np.nan),
                cost_origin=rec.event_cost_origin[m].sum(axis=0))


def m4_realised(res) -> dict:
    """For the crossflow (V8): the realised M4 completion share and agent errors per task."""
    modes = np.asarray(res.meta["modes"])
    arr = per_task(res, "arrivals")
    done = per_task(res, "agent_done")
    errs = per_task(res, "err_now")
    m4 = modes == M4
    return dict(completion=np.where(m4 & (arr > 0), done / np.where(arr > 0, arr, 1), np.nan),
                agent_errors=np.where(m4, errs, np.nan))


def m3_tasks(res) -> np.ndarray:
    return np.asarray(res.meta["modes"]) == M3


__all__ = ["total_cost", "loss", "j_sim", "cost_cvar", "fill_rate", "omega", "error_bullwhip", "truncation_share",
           "utilisation", "pool_hours", "per_task", "delays", "review_quality", "event_stats", "m4_realised",
           "ECHELONS"]
