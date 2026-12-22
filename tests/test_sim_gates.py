"""Gates of the simulator's flows (ADR 0021, decision 5; the simulator specification in online supplement S4)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

import allocation_helpers  # noqa: F401,E402  (puts src on the path)
from simulation.config import build_config  # noqa: E402
from simulation.gates import GATES, GateBank, gating_tasks  # noqa: E402
from simulation.inventory import E1, E2, E3, ORDER, RECEIPT, SHIPMENT, Chain, FlowItem  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TASKS = [r["task_id"] for r in csv.DictReader(open(REPO / "data" / "raw" / "task-catalogue.csv", encoding="utf-8"))]
POS = {t: i for i, t in enumerate(TASKS)}


class Counters:
    def __init__(self):
        self.A_cum = np.zeros(len(TASKS))
        self.C_cum = np.zeros(len(TASKS))


def item(flow, k, amt=100.0, day=0):
    return FlowItem(flow, k, np.full(4, amt), day)


def test_gate_table_is_the_adr_table():
    assert GATES[(ORDER, E3)] == ("E3-04", "E3-08")
    assert GATES[(SHIPMENT, E2)] == ("E2-01", "E2-07", "E2-08")
    assert GATES[(RECEIPT, E3)] == ("E3-09", "E3-12", "E3-13", "E3-05")
    assert len(gating_tasks()) == 15 and gating_tasks() <= set(TASKS)
    with pytest.raises(ValueError):
        GateBank(TASKS[:5], Counters())


def test_windows_shares_and_monotone_release():
    c = Counters()
    bank = GateBank(TASKS, c)
    g = POS["E1-02"]
    c.A_cum[g] = 10
    first = item(ORDER, E1)
    bank.submit(first)
    c.A_cum[g] = 25
    second = item(ORDER, E1)
    bank.submit(second)
    assert first.windows[0][0] == 0 and first.windows[1][0] == 10
    assert second.windows[0][0] == 10 and second.windows[1][0] == 25
    c.C_cum[g] = 5
    out = bank.release(0)
    assert len(out) == 1 and out[0][0] is first and np.allclose(out[0][1], 50.0)
    assert bank.release(0) == []                                          # nothing new, nothing returned
    c.C_cum[g] = 17
    out = dict((id(i), a) for i, a in bank.release(1))
    assert np.allclose(out[id(first)], 50.0) and np.allclose(out[id(second)], 100.0 * 7 / 15)
    c.C_cum[g] = 25
    out = bank.release(2)
    assert len(out) == 1 and np.allclose(out[0][1], 100.0 * 8 / 15)
    assert bank.held() == []


def test_minimum_over_gates_and_empty_windows():
    c = Counters()
    bank = GateBank(TASKS, c)
    gs = [POS[t] for t in GATES[(SHIPMENT, E2)]]
    c.A_cum[gs] = [10, 20, 40]
    ship = item(SHIPMENT, E2)
    bank.submit(ship)
    c.C_cum[gs] = [10, 5, 40]                                             # the carrier booking lags
    (_, amt), = bank.release(0)
    assert np.allclose(amt, 25.0)
    # no new cases of any gate since the last item: its window is empty and it passes at once
    again = item(SHIPMENT, E2)
    bank.submit(again)
    out = dict((id(i), a) for i, a in bank.release(1))
    assert np.allclose(out[id(again)], 100.0)
    # a flow item at another echelon has its own windows
    rec = item(RECEIPT, E3)
    bank.submit(rec)
    assert bank.share(rec) == 1.0


def test_chain_waits_for_a_held_gate_and_catches_up():
    """E1-02 stops completing from day 50 to day 79: E1's orders wait, E2 does not see them, and the
    inventory positions stay exact; on day 80 the backlog is done and every order moves."""
    cfg = build_config(values={"lead_E4_cv": 0.0, "demand_cv": 0.0})
    days = 200
    c = Counters()
    bank = GateBank(TASKS, c)
    ch = Chain(cfg, days, gates=bank)
    ch.initialise()
    demand = np.full(4, 2500.0 / 5)
    gating = [POS[t] for t in gating_tasks()]
    g = POS["E1-02"]
    held_orders = []
    for t in range(days):
        ch.arrivals(t)
        c.A_cum[gating] += 10                                             # cases arrive
        frozen = c.C_cum[g]
        c.C_cum[gating] = c.A_cum[gating]                                 # steps 4-5: the pool keeps up
        if 50 <= t < 80:
            c.C_cum[g] = frozen                                           # ... except E1-02
        ch.settle(t)
        ch.serve(demand)
        if t % 5 == 4:
            ch.review(demand * 5, t)
        held_orders.append(sum(1 for it in bank.held() if it.flow == ORDER and it.echelon == E1))
        assert np.allclose(ch.positions_from_parts(t + 1), ch.ip, atol=1e-6)
    assert held_orders[79] == 6                                            # the orders of days 54 ... 79
    assert held_orders[80] == 0 and max(held_orders[81:]) == 0
    assert max(held_orders[:50]) == 0
