"""End-customer demand and the shared forecast (the simulator specification in online supplement S4).

Demand per family and week: D_w - mu = rho (D_{w-1} - mu) + eps_w, eps_w ~ N(0, (cv mu)^2), floored at 0.
The shared forecast is the minimum mean-square-error forecast of AR(1) demand (Holland & Sodhi 2004,
p. 254): F_w^{w+i} = mu + rho^i (D_w - mu), plus a bias per family from forecast-case errors.
"""

from __future__ import annotations

import numpy as np


def demand_path(rng: np.random.Generator, weeks: int, families: int, mu: float, rho: float, cv: float,
                shock: np.ndarray | None = None) -> np.ndarray:
    """Weekly demand, shape (weeks, families). shock: multiplier of mu per week (demand-shock scenario)."""
    eps = rng.standard_normal((weeks, families)) * cv * mu
    mult = np.ones(weeks) if shock is None else np.asarray(shock, dtype=float)
    D = np.empty((weeks, families))
    dev = eps[0] / np.sqrt(max(1e-12, 1.0 - rho * rho))          # start in the stationary distribution
    for w in range(weeks):
        if w > 0:
            dev = rho * dev + eps[w]
        D[w] = np.maximum(0.0, mu * mult[w] + dev)
    return D


class SharedForecast:
    """MMSE forecast of AR(1) end-customer demand, shared by the echelons; it does not know of shocks."""

    def __init__(self, families: int, mu: float, rho: float):
        self.mu, self.rho = mu, rho
        self.last = np.full(families, mu)
        self.bias = np.zeros(families)

    def update(self, demand_week: np.ndarray) -> None:
        self.last = np.asarray(demand_week, dtype=float).copy()

    def ahead(self, i: int) -> np.ndarray:
        """Forecast for i weeks ahead, per family."""
        return self.mu + self.rho ** i * (self.last - self.mu) + self.bias

    def sum_ahead(self, start: int, length: int) -> np.ndarray:
        """Sum of the forecasts for weeks start+1 ... start+length ahead."""
        return length * (self.mu + self.bias) + self.window_weight(start, length) * (self.last - self.mu)

    def window_weight(self, start: int, length: int) -> float:
        """sum_{i=1}^{length} rho^(start+i): sum_ahead = length (mu + bias) + this weight (last - mu)."""
        return float(sum(self.rho ** (start + i) for i in range(1, length + 1)))


def forecast_error_sd(rho: float, sigma: float, offset: int, length: int) -> float:
    """SD of the forecast error of demand summed over weeks offset+1 ... offset+length (AR(1), MMSE).

    D_{w+j} - F_w^{w+j} = sum_{l=1}^{j} rho^(j-l) eps_{w+l}; collecting each eps_{w+l} over the window gives
    coefficients c_l = sum_{j in window, j >= l} rho^(j-l).
    """
    lo, hi = offset + 1, offset + length
    var = 0.0
    for l in range(1, hi + 1):
        c = sum(rho ** (j - l) for j in range(max(l, lo), hi + 1))
        var += c * c
    return float(sigma * np.sqrt(var))


def core_order_variance(rho: float, sigma: float, cum_lead: int) -> float:
    """Core variance of an echelon's order (Holland & Sodhi 2004, p. 255, citing Sodhi 2004).

    V = sigma^2 / (1 - rho^2) [ rho^(2L+2) + (1 - rho^2) ((1 - rho^(L+1)) / (1 - rho))^2 ], L the cumulative lead time.
    """
    L = cum_lead
    geo = (1 - rho ** (L + 1)) / (1 - rho) if rho != 1 else L + 1
    return float(sigma ** 2 / (1 - rho ** 2) * (rho ** (2 * L + 2) + (1 - rho ** 2) * geo ** 2))
