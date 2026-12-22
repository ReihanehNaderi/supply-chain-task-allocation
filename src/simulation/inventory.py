"""The physical chain: echelons E1-E3, the external supplier E4, orders, shipments and costs
(the simulator specification in online supplement S4; ADR 0021, decision 3).

Timing (the simulator specification in online supplement S4):
- an item dispatched on day d with a lead time of l working days arrives at the start of day d + l + 1,
  so it spends l full working days in transit;
- every echelon reviews at the end of the last day of each week, so the order it places must cover the
  demand of P_k = L_k + 1 weeks (lead time plus review period), where L_k = lead days / 5;
- echelon k's order-up-to target sums the shared forecast over weeks Lambda_{k-1} + 1 ... Lambda_{k-1} + P_k,
  with Lambda_{k-1} = P_1 + ... + P_{k-1} (Holland & Sodhi 2004, pp. 254-255).

Flows pass gates (the simulator specification in online supplement S4). The chain submits flow items to a gate bank and acts on
what the bank releases. `OpenGates` releases everything at once; it is the bank of the chain checks
V1-V3, which run without the case layer.

The inventory position IP_k is kept by its accounting identity: it rises by every order k places and falls
by every order released to k (at E1: by end-customer demand, or only by its served part under lost
sales). `positions_from_parts` recomputes it from the physical state as an invariant check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SimConfig
from .demand import SharedForecast, demand_path, forecast_error_sd

E1, E2, E3 = 0, 1, 2
ECHELONS = 3
BUFFER_DAYS = 600            # room for transit beyond the horizon (longest lead time, gamma tail, delays)

ORDER, SHIPMENT, RECEIPT = "order", "shipment", "receipt"


@dataclass
class FlowItem:
    """A flow item: an order placed by `echelon`, a shipment `echelon` must send, or a receipt at `echelon`."""
    flow: str
    echelon: int
    amount: np.ndarray           # units per family
    day: int
    released: float = 0.0        # share released so far
    windows: list = field(default_factory=list)   # used by the gate bank

    def pending(self) -> np.ndarray:
        return self.amount * (1.0 - self.released)


class OpenGates:
    """A gate bank with no gating tasks: every item is released in full when submitted."""

    def __init__(self):
        self._out = []

    def submit(self, item: FlowItem) -> None:
        self._out.append((item, item.amount.copy()))
        item.released = 1.0

    def release(self, day: int) -> list:
        out, self._out = self._out, []
        return out

    def held(self) -> list:
        return []


def lead_weeks(cfg: SimConfig) -> np.ndarray:
    days = cfg["review_days"]
    leads = np.array([cfg["lead_E1"], cfg["lead_E2"], cfg["lead_E3"]]) / days
    if np.any(np.abs(leads - np.round(leads)) > 1e-9):
        raise ValueError("lead times must be whole weeks of working days")
    return np.round(leads).astype(int)


def protection_weeks(cfg: SimConfig) -> np.ndarray:
    """P_k = L_k + 1 weeks for E1, E2, E3 (lead time plus the review period)."""
    return lead_weeks(cfg) + 1


def offsets(P: np.ndarray) -> np.ndarray:
    """Lambda_{k-1} = P_1 + ... + P_{k-1} for k = 1, 2, 3."""
    return np.concatenate([[0], np.cumsum(P)[:-1]]).astype(int)


def safety_stocks(cfg: SimConfig) -> np.ndarray:
    """s_k = z sigma_k: the forecast error over echelon k's protection window; at E3, plus the E4 lead time.

    The E4 lead time is gamma with mean L_3 and coefficient of variation S12, which adds the variance
    mu^2 (S12 L_3)^2 (L_3 in weeks) to the demand over E3's protection period.
    """
    P = protection_weeks(cfg)
    Lam = offsets(P)
    sigma = cfg["demand_cv"] * cfg["mu_week"]
    sd = np.array([forecast_error_sd(cfg["ar1_rho"], sigma, int(Lam[k]), int(P[k])) for k in range(ECHELONS)])
    lead3 = cfg["lead_E3"] / cfg["review_days"]
    sd[E3] = np.sqrt(sd[E3] ** 2 + (cfg["mu_week"] * cfg["lead_E4_cv"] * lead3) ** 2)
    return cfg["safety_z"] * sd


def e4_lead_table(cfg: SimConfig, days: int, rng: np.random.Generator | None) -> np.ndarray:
    """E4 lead times in whole working days, one per release day and family (S11 mean, S12 coefficient of variation).

    Gamma distributed, at least one day. A table drawn once per replication lets every chain of a run and
    every policy use the same lead time for a lot released on the same day (common random numbers).
    Without a generator, or with S12 = 0, every lead time is the mean.
    """
    F = int(cfg["families"])
    mean, cv = float(cfg["lead_E3"]), float(cfg["lead_E4_cv"])
    if cv <= 0 or rng is None:
        return np.full((days, F), round(mean), dtype=np.int64)
    shape = 1.0 / (cv * cv)
    return np.maximum(1, np.rint(rng.gamma(shape, mean / shape, size=(days, F)))).astype(np.int64)


class Chain:
    """State and dynamics of the physical chain, per echelon and family."""

    def __init__(self, cfg: SimConfig, total_days: int, gates=None, rng_e4: np.random.Generator | None = None,
                 truncate: bool | None = None, e4_table: np.ndarray | None = None):
        self.cfg = cfg
        self.F = int(cfg["families"])
        self.wd = int(cfg["review_days"])
        self.mu = cfg["mu_week"]
        self.truncate = cfg.truncate if truncate is None else truncate
        self.backorders_e1 = cfg.e1_backorders
        self.gates = gates if gates is not None else OpenGates()
        self.L = lead_weeks(cfg)
        self.P = self.L + 1
        self.Lam = offsets(self.P)
        self.lead_days = self.L * self.wd
        self.s = safety_stocks(cfg)
        self.forecast = SharedForecast(self.F, self.mu, cfg["ar1_rho"])
        self._wt = np.array([self.forecast.window_weight(int(self.Lam[k]), int(self.P[k]))
                             for k in range(ECHELONS)])[:, None]
        self._Pc = self.P.astype(float)[:, None]
        F, K = self.F, ECHELONS
        self.horizon = total_days + BUFFER_DAYS
        self._flag = [bytearray(self.horizon) for _ in range(K)]   # a day with something due to arrive at k
        self._has_due = [False] * K
        self._last_day = 0                               # the latest day anything is due to arrive
        self._no_loss = np.zeros(F)
        # physical state
        self.on_hand = np.zeros((K, F))                  # usable stock
        self.backlog_e1 = np.zeros(F)                    # end-customer backorders at E1
        self.due = np.zeros((K, F))                      # E2, E3: released orders not shipped for lack of stock
        self.transit = np.zeros((K, self.horizon, F))    # arrivals into echelon k by day
        self.late = np.zeros((K, self.horizon, F))       # arrivals already delayed at receipt (no second delay)
        self.ip = np.zeros((K, F))                       # inventory positions (accounting identity)
        # hooks for the event mechanisms (the simulator specification in online supplement S4)
        self.order_adjust = np.zeros((K, F))             # (A) added to the next order of the family
        self.target_shift = np.zeros((K, F))             # (H) moves the ordering target
        self.dispatch_delay = [[[] for _ in range(F)] for _ in range(K)]   # (C, F) next units shipped to k
        self.arrival_delay = [[[] for _ in range(F)] for _ in range(K)]    # (C customs, H receipts) at k
        self.supplier_shift = np.zeros(F)                # (F) share of E4 inbound with a longer lead time
        self.supplier_extra_days = int(cfg["supplier_lead_shift"])
        # E4 lead times in working days, one per release day and family (common random numbers)
        if e4_table is None:
            e4_table = e4_lead_table(cfg, self.horizon, rng_e4)
        if e4_table.shape[0] < self.horizon or e4_table.shape[1] != F:
            raise ValueError("the E4 lead table must cover the horizon for every family")
        self.e4_table = e4_table
        # records
        self.trunc_binds = np.zeros((K, F), dtype=int)
        self.received_cum = np.zeros((K, F))             # orders released to k by the order gate of k - 1
        self.weeks_reviewed = 0

    # ---- set-up -------------------------------------------------------------------------------
    def targets(self) -> np.ndarray:
        """Order-up-to targets per echelon and family: forecast over P_k weeks offset by Lambda_{k-1}, plus s_k."""
        fc = self.forecast
        return (self._Pc * (fc.mu + fc.bias) + self._wt * (fc.last - fc.mu) + self.s[:, None]
                + self.target_shift)

    def initialise(self) -> None:
        """The state right after a review at the end of day -1, with demand at its mean.

        Each echelon has the P_k = L_k + 1 weekly shipments of mu per family in transit that were dispatched at
        the ends of the last P_k weeks, and usable stock equal to its target net of that pipeline, so its
        inventory position equals its target.
        """
        T = self.targets()
        for k in range(ECHELONS):
            pipe = 0.0
            for j in range(1, int(self.P[k]) + 1):
                dispatched = -1 - (j - 1) * self.wd
                arrive = dispatched + int(self.lead_days[k]) + 1
                if arrive >= 0:
                    self._add_transit(k, arrive, self.mu)
                    pipe += self.mu
            self.on_hand[k] = np.maximum(0.0, T[k] - pipe)
            self.ip[k] = self.on_hand[k] + pipe

    # ---- daily steps (the simulator specification in online supplement S4) --------------------------------------------
    def arrivals(self, day: int) -> None:
        """shipments due today arrive and enter their receipt gates."""
        for k in range(ECHELONS):
            if not self._flag[k][day]:
                continue
            amt = self.transit[k, day].copy()
            self.transit[k, day] = 0.0
            if any(self.arrival_delay[k]):
                amt = self._take_delayed(self.arrival_delay[k], amt, k, day, late=True)
            amt += self.late[k, day]
            self.late[k, day] = 0.0
            if amt.any():
                self.gates.submit(FlowItem(RECEIPT, k, amt, day))

    def settle(self, day: int) -> None:
        """Steps 6 and 8: act on what the gates release, then ship what is due from usable stock."""
        while True:
            out = self.gates.release(day)
            if not out:
                break
            for item, amt in out:
                if item.flow == RECEIPT:
                    self.on_hand[item.echelon] += amt
                elif item.flow == ORDER:
                    self._order_released(item.echelon, amt, day)
                else:
                    self.due[item.echelon] += amt
                    self._has_due[item.echelon] = True
        for k in (E2, E3):
            if not self._has_due[k]:
                continue
            # what is due is shipped from usable stock; a negative amount due (a return, untruncated
            # configuration only) is credited at once and leaves the receiver on arrival
            due = self.due[k]
            send = np.minimum(np.maximum(due, 0.0), np.maximum(self.on_hand[k], 0.0)) + np.minimum(due, 0.0)
            if send.any():
                self.due[k] -= send
                self.on_hand[k] -= send
                self._dispatch(k - 1, send, day)
            self._has_due[k] = bool(self.due[k].any())

    def serve(self, demand_day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """end-customer demand of the day at E1. Returns (served on the day of demand, lost)."""
        owed = self.backlog_e1 + demand_day
        served = np.clip(self.on_hand[E1], 0.0, owed)
        self.on_hand[E1] -= served
        served_today = np.maximum(0.0, served - self.backlog_e1)
        if self.backorders_e1:
            self.backlog_e1 = owed - served
            self.ip[E1] -= demand_day
            return served_today, self._no_loss
        self.backlog_e1 = self._no_loss.copy()
        self.ip[E1] -= served
        return served_today, owed - served

    def review(self, demand_week: np.ndarray, day: int, deviations: np.ndarray | None = None) -> np.ndarray:
        """on the last day of a week: update the forecast, then E1, E2, E3 order in turn.

        deviations: units added to each echelon's order, shape (3, F) (the V3 check). Returns the orders.
        """
        self.forecast.update(demand_week)
        T = self.targets()
        orders = np.zeros((ECHELONS, self.F))
        for k in range(ECHELONS):
            self.settle(day)                       # the order released by k - 1 reaches k first
            q = T[k] - self.ip[k] + self.order_adjust[k]
            if deviations is not None:
                q = q + deviations[k]
            self.order_adjust[k] = 0.0
            if self.truncate:
                neg = q < 0
                self.trunc_binds[k] += neg
                q = np.where(neg, 0.0, q)
            orders[k] = q
            self.ip[k] += q
            self.gates.submit(FlowItem(ORDER, k, q.copy(), day))
        self.settle(day)
        self.weeks_reviewed += 1
        return orders

    # ---- internals ----------------------------------------------------------------------------
    def _order_released(self, k: int, amt: np.ndarray, day: int) -> None:
        if k == E3:
            self._dispatch_e4(amt, day)
            return
        self.received_cum[k + 1] += amt
        self.ip[k + 1] -= amt
        self.gates.submit(FlowItem(SHIPMENT, k + 1, amt.copy(), day))

    def _add_transit(self, k: int, day: int, amt, f=None, late: bool = False) -> None:
        arr = self.late if late else self.transit
        if f is None:
            arr[k, day] += amt
        else:
            arr[k, day, f] += amt
        self._flag[k][day] = 1
        if day > self._last_day:
            self._last_day = day

    def _dispatch(self, k_to: int, amt: np.ndarray, day: int) -> None:
        arrive = day + int(self.lead_days[k_to]) + 1
        if any(self.dispatch_delay[k_to]):
            amt = self._take_delayed(self.dispatch_delay[k_to], amt, k_to, arrive)
        self._add_transit(k_to, arrive, amt)

    def _dispatch_e4(self, amt: np.ndarray, day: int) -> None:
        """E4 ships E3's order: one lot per family, with a gamma lead time in whole days.

        Without truncation an order can be negative: it is a return and travels like a lot (the analytic
        model of V1-V3). With truncation every amount is at least zero.
        """
        for f in range(self.F):
            if amt[f] == 0:
                continue
            arrive = day + int(self.e4_table[day, f]) + 1
            shifted = amt[f] * min(1.0, self.supplier_shift[f])
            self._add_transit(E3, arrive, amt[f] - shifted, f)
            if shifted != 0:                 # a return (untruncated only) shifts with its lot too
                self._add_transit(E3, arrive + self.supplier_extra_days, shifted, f)

    def _take_delayed(self, ledgers: list, amt: np.ndarray, k: int, base_day: int, late: bool = False) -> np.ndarray:
        """The next units of each family named by a delay ledger move to base_day + their extra days.

        A ledger entry is [units left, extra days], served first come, first served. Units delayed at
        receipt go to `late`, so they are not delayed a second time. Returns the rest.
        """
        amt = amt.copy()
        for f in range(self.F):
            led = ledgers[f]
            while led and amt[f] > 0:
                units, extra = led[0]
                if extra < 1:
                    raise ValueError("a delay must be at least one day")
                take = min(units, amt[f])
                amt[f] -= take
                self._add_transit(k, base_day + int(extra), take, f, late=late)
                if take >= units:
                    led.pop(0)
                else:
                    led[0][0] = units - take
        return amt

    # ---- state measures and checks ------------------------------------------------------------
    def pipeline_units(self, day: int) -> float:
        """Goods owned but not yet usable at the end of `day`: in transit to an echelon (arriving after `day`,
        delayed units included) and receipts held at its gates. Untruncated returns are not counted."""
        end = self._last_day + 1                         # nothing is due after the latest scheduled arrival
        units = (float(np.maximum(self.transit[:, day + 1:end], 0.0).sum())
                 + float(np.maximum(self.late[:, day + 1:end], 0.0).sum())) if end > day + 1 else 0.0
        for item in self.gates.held():
            if item.flow == RECEIPT:
                units += float(np.maximum(item.pending(), 0.0).sum())
        return units

    def daily_costs(self, lost: np.ndarray | None = None, day: int | None = None) -> dict:
        """Holding on every good an echelon owns (usable stock, and with `day` the pipeline: goods in transit
        and receipts held at gates; ADR 0021, the authors' decision of 2026-11-21), backorders at E1 and
        internally, and lost sales (a week's backorder)."""
        h = self.cfg["unit_value"] * self.cfg["holding_rate"] / 240.0
        return {
            "holding": float(h * np.maximum(self.on_hand, 0.0).sum()),
            "pipeline": 0.0 if day is None else float(h * self.pipeline_units(day)),
            "backorder_e1": float(self.cfg["backorder_ratio_E1"] * h * self.backlog_e1.sum()),
            "backorder_internal": float(self.cfg["backorder_ratio_internal"] * h * np.maximum(self.due[E2:], 0.0).sum()),
            "lost": 0.0 if lost is None else float(self.cfg["backorder_ratio_E1"] * h * self.wd * np.sum(lost)),
        }

    def positions_from_parts(self, day: int) -> np.ndarray:
        """Inventory positions recomputed from the physical state (invariant: equal to self.ip).

        IP_k = usable stock - what k owes downstream + everything ordered by k and not yet usable at k:
        k's orders held by gates, shipments to k held by gates or due at k + 1, goods in transit to k,
        and receipts at k held by gates.
        """
        ip = self.on_hand.copy()
        ip[E1] -= self.backlog_e1
        ip -= self.due
        ip += self.transit[:, day:, :].sum(axis=1) + self.late[:, day:, :].sum(axis=1)
        for item in self.gates.held():
            p = item.pending()
            if item.flow == ORDER:
                ip[item.echelon] += p                   # ordered, not yet received by the supplier
            elif item.flow == SHIPMENT:
                ip[item.echelon] -= p                   # owed downstream by the shipper
                ip[item.echelon - 1] += p               # on order for the receiver
            else:
                ip[item.echelon] += p                   # received, not yet usable
        for k in (E2, E3):
            ip[k - 1] += self.due[k]                    # owed by the supplier to k - 1: on order for k - 1
        return ip


def run_chain(cfg: SimConfig, weeks: int, seed_demand: np.random.Generator | None = None, demand=None,
              deviations=None, truncate: bool | None = None, rng_e4: np.random.Generator | None = None,
              check_every: int = 0) -> dict:
    """The chain alone, with open gates and no task errors (the configuration of V1-V3).

    It follows the day order of the simulator specification in online supplement S4 with the case layer left out.
    demand: None (drawn from seed_demand) or a given array (weeks, F), so that several blocks of families
    can share one demand path (common random numbers).
    deviations: None or an array (weeks, 3, F) of units added to the echelons' orders.
    Returns weekly demand (weeks, F), weekly orders (weeks, 3, F), and service per week.
    """
    F, wd = int(cfg["families"]), int(cfg["review_days"])
    days = weeks * wd
    if demand is None:
        if seed_demand is None:
            raise ValueError("give either a demand path or a demand generator")
        D = demand_path(seed_demand, weeks, F, cfg["mu_week"], cfg["ar1_rho"], cfg["demand_cv"])
    else:
        D = np.asarray(demand, dtype=float)
        if D.shape != (weeks, F):
            raise ValueError(f"demand must have shape {(weeks, F)}")
    ch = Chain(cfg, days, rng_e4=rng_e4, truncate=truncate)
    ch.initialise()
    orders = np.zeros((weeks, ECHELONS, F))
    served = np.zeros((weeks, F))
    lost = np.zeros((weeks, F))
    for w in range(weeks):
        daily = D[w] / wd
        for d in range(wd):
            t = w * wd + d
            ch.arrivals(t)
            ch.settle(t)
            s, l = ch.serve(daily)
            served[w] += s
            lost[w] += l
            if d == wd - 1:
                dev = None if deviations is None else deviations[w]
                orders[w] = ch.review(D[w], t, dev)
            if check_every and t % check_every == 0:
                assert np.allclose(ch.positions_from_parts(t + 1), ch.ip, rtol=0, atol=1e-6 * cfg["mu_week"])
    return {"demand": D, "orders": orders, "served": served, "lost": lost, "chain": ch}
