"""Gates: flows wait for the tasks they need (the simulator specification in online supplement S4; ADR 0021, decision 5).

Each gating task g has two counters over the run, kept by the case layer: A_g, its cumulative cases arrived,
and C_g, its cumulative cases done. Under FIFO, the cases that arrived up to the creation of a flow item are
done once C_g reaches the value A_g had then.

A flow item records, for each of its gates, the window (A_g at the creation of its predecessor in the same
flow, A_g at its own creation]. Its releasable share for gate g is the share of that window done,
clip((C_g - lo) / (hi - lo), 0, 1), and 1 for an empty window. The released share is the minimum over the
item's gates, and the newly released amount moves on that day.

The gate bank has the API of `inventory.OpenGates`: submit, release, held.
"""

from __future__ import annotations

import numpy as np

from .inventory import E1, E2, E3, ORDER, RECEIPT, SHIPMENT, FlowItem

EPS = 1e-12

GATES = {
    (ORDER, E1): ("E1-02",),
    (ORDER, E2): ("E2-04",),
    (ORDER, E3): ("E3-04", "E3-08"),
    (SHIPMENT, E2): ("E2-01", "E2-07", "E2-08"),            # E2 ships to E1: order entry, carrier, documents
    (SHIPMENT, E3): ("E3-01", "E3-15"),                     # E3 ships to E2: order entry, documents
    (RECEIPT, E1): ("E1-03",),
    (RECEIPT, E2): ("E2-05",),
    (RECEIPT, E3): ("E3-09", "E3-12", "E3-13", "E3-05"),    # customs, booking, inspection, schedule
}


def gating_tasks() -> set:
    return {t for tasks in GATES.values() for t in tasks}


class GateBank:
    """Gates of the chain's flows, driven by the case layer's counters A_cum and C_cum.

    The shares of held items change only when a completion counter moves or an item is submitted, so a
    release with neither returns at once. Windows are kept as plain lists (at most four gates per item).
    """

    def __init__(self, task_ids: list, counters):
        self.counters = counters
        pos = {t: i for i, t in enumerate(task_ids)}
        missing = sorted(gating_tasks() - set(pos))
        if missing:
            raise ValueError(f"gating tasks missing from the instance: {missing}")
        self.idx = {key: [pos[t] for t in tasks] for key, tasks in GATES.items()}
        self.last = {key: [0.0] * len(tasks) for key, tasks in GATES.items()}
        self._held: list = []
        self._dirty = False
        self._last_C: np.ndarray | None = None

    def submit(self, item: FlowItem) -> None:
        key = (item.flow, item.echelon)
        A = self.counters.A_cum
        hi = [float(A[i]) for i in self.idx[key]]
        item.windows = [self.last[key], hi]
        self.last[key] = hi
        item.released = 0.0
        self._held.append(item)
        self._dirty = True

    def share(self, item: FlowItem, C: list | None = None) -> float:
        """The releasable share of an item: the minimum over its gates of the share of its window done."""
        if C is None:
            C = np.asarray(self.counters.C_cum, dtype=float).tolist()
        lo, hi = item.windows
        s = 1.0
        for g, a, b in zip(self.idx[(item.flow, item.echelon)], lo, hi):
            width = b - a
            if width > EPS:
                x = (C[g] - a) / width
                x = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
                if x < s:
                    s = x
        return s

    def release(self, day: int) -> list:
        if not self._held:
            return []
        C_now = np.asarray(self.counters.C_cum, dtype=float)
        if not self._dirty and self._last_C is not None and np.array_equal(C_now, self._last_C):
            return []
        C = C_now.tolist()
        out, keep = [], []
        for item in self._held:
            s = self.share(item, C)
            if s >= 1.0 - EPS:
                s = 1.0
            if s > item.released + EPS:
                out.append((item, item.amount * (s - item.released)))
                item.released = s
            if item.released < 1.0:
                keep.append(item)
        self._held = keep
        self._dirty = False
        self._last_C = C_now.copy()
        return out

    def held(self) -> list:
        return list(self._held)
