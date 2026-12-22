"""The shared pool of people: queue, capacity, overtime and realised review quality
(the simulator specification in online supplement S4; ADR 0021, decisions 5 and 6).

- Capacity is H/20 hours a day (scaled in the reviewer-shortage scenario; zero is allowed).
- One FIFO queue of work items. With `priority_queue`, the items of tasks that gate a flow are worked
  first, then the others, FIFO within each.
- Each day the regular hours go to the items in order; an item may be split, whole cases complete and
  partial hours carry over. Items that have waited S18 days are then finished in overtime.
- Realised load: rho_t = (backlog at the start of the S21-day window + pool hours arriving in the window)
  / (capacity of the window). delta_t = delta(rho_t) applies to the reviews completed on day t.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from allocation.core import delta

from .config import SimConfig

EPS = 1e-9
ZERO_CAPACITY_LOAD = 1e9      # the load of a window with no capacity and some demand


@dataclass
class WorkItem:
    """A task's cohort of pool work from one day.

    kind: "human" (a person does the case: M0, M1 exceptions, M2 escalations, M4 fallbacks),
    "review" (M3 approval), or "hours" (M4 monitoring: hours only, no cases).
    """
    task: int
    day: int
    kind: str
    h: float                   # hours per case (the total hours for "hours" items)
    n: int                     # cases (0 for "hours")
    fam: np.ndarray            # family of each case
    u: np.ndarray              # the outcome uniform of each case
    wrong: np.ndarray | None   # review items: whether the AI output is wrong
    e_h: float                 # the person's error (q of the reviewer) in the month of arrival
    gating: bool = False
    done: int = 0              # cases completed
    carry: float = 0.0         # hours already spent on the next case (or, for "hours", spent so far)

    def remaining_hours(self) -> float:
        if self.kind == "hours":
            return max(0.0, self.h - self.carry)
        return max(0.0, (self.n - self.done) * self.h - self.carry)


class Pool:
    """Queue and capacity of the shared pool."""

    def __init__(self, cfg: SimConfig, rv, H_month: float, n_tasks: int, priority: bool | None = None):
        self.cfg = cfg
        self.rv = rv
        self.cap_day = float(H_month) / float(cfg["days_per_month"])
        self.overtime_after = int(cfg["overtime_after"])
        self.window = int(cfg["load_window"])
        self.priority = cfg.priority_queue if priority is None else priority
        self.queues = (deque(), deque()) if self.priority else (deque(),)
        self.arrived = []           # pool hours arriving per day
        self.capacity = []          # capacity per day
        self.backlog_end = []       # backlog hours at the end of each day
        self.rho = []
        self.delta = []
        self.regular = []
        self.overtime = []
        self.delay_hist = np.zeros((n_tasks, self.overtime_after + 2))
        self._today = 0.0
        self._bl = 0.0             # backlog hours, kept incrementally

    # ---- arrivals and load ---------------------------------------------------------------------
    def add(self, items: list) -> None:
        for it in items:
            q = self.queues[0] if (not self.priority or it.gating) else self.queues[1]
            q.append(it)
            h = it.remaining_hours()
            self._today += h
            self._bl += h

    def backlog(self) -> float:
        return max(0.0, self._bl)

    def backlog_recount(self) -> float:
        """The backlog summed over the queue (a check of the incremental count)."""
        return float(sum(it.remaining_hours() for q in self.queues for it in q))

    def open_day(self, day: int, capacity: float | None = None) -> float:
        """Record today's arrivals and capacity; return delta_t for the reviews completed today."""
        cap = self.cap_day if capacity is None else float(capacity)
        self.arrived.append(self._today)
        self.capacity.append(cap)
        self._today = 0.0
        lo = max(0, day - self.window + 1)
        start_backlog = self.backlog_end[lo - 1] if lo >= 1 else 0.0
        demand = start_backlog + sum(self.arrived[lo:day + 1])
        cap_w = sum(self.capacity[lo:day + 1])
        if cap_w > 0:
            rho = demand / cap_w
        else:
            rho = ZERO_CAPACITY_LOAD if demand > 0 else 0.0
        d = float(delta(rho, self.rv))
        self.rho.append(rho)
        self.delta.append(d)
        return d

    # ---- work --------------------------------------------------------------------------------
    def work(self, day: int) -> list:
        """Work through the queue on day `day`. Returns completions [(item, first case, cases)]."""
        avail = self.capacity[day]
        out = []
        for q in self.queues:
            while q and avail > EPS:
                it = q[0]
                avail = self._advance(it, avail, out)
                if it.remaining_hours() <= EPS:
                    q.popleft()
        regular = self.capacity[day] - avail
        self._bl -= regular
        overtime = 0.0
        for q in self.queues:
            keep = deque()
            while q:
                it = q.popleft()
                if day - it.day >= self.overtime_after:
                    h = it.remaining_hours()
                    overtime += h
                    self._bl -= h
                    self._finish(it, out)
                else:
                    keep.append(it)
            q.extend(keep)
        self.regular.append(regular)
        self.overtime.append(overtime)
        self.backlog_end.append(self.backlog())
        for it, first, k in out:
            if k:
                self.delay_hist[it.task, min(day - it.day, self.overtime_after + 1)] += k
        return out

    def _advance(self, it: WorkItem, avail: float, out: list) -> float:
        if it.kind == "hours":
            spend = min(avail, it.remaining_hours())
            it.carry += spend
            return avail - spend
        left = it.n - it.done
        if it.h <= EPS:
            out.append((it, it.done, left))
            it.done = it.n
            return avail
        k = min(left, int(np.floor((it.carry + avail) / it.h + EPS)))
        if k == left:
            spend = left * it.h - it.carry
            it.carry = 0.0
            avail -= spend
        else:
            it.carry = it.carry + avail - k * it.h
            avail = 0.0
        if k:
            out.append((it, it.done, k))
            it.done += k
        return max(0.0, avail)

    def _finish(self, it: WorkItem, out: list) -> None:
        if it.kind == "hours":
            it.carry = it.h
            return
        left = it.n - it.done
        if left:
            out.append((it, it.done, left))
        it.done, it.carry = it.n, 0.0

    # ---- measures ----------------------------------------------------------------------------
    def utilisation(self, days: slice | None = None) -> float:
        """Realised mean utilisation: pool hours arrived over capacity."""
        a = np.asarray(self.arrived)[days] if days is not None else np.asarray(self.arrived)
        c = np.asarray(self.capacity)[days] if days is not None else np.asarray(self.capacity)
        return float(a.sum() / c.sum()) if c.sum() > 0 else float("inf")

    def delays(self, task: int) -> tuple[float, float]:
        """Mean and 95th percentile of the days from arrival to completion of a task's pool cases."""
        h = self.delay_hist[task]
        tot = h.sum()
        if tot == 0:
            return float("nan"), float("nan")
        d = np.arange(h.size)
        cum = np.cumsum(h) / tot
        return float((d * h).sum() / tot), float(d[np.searchsorted(cum, 0.95 - 1e-12)])
