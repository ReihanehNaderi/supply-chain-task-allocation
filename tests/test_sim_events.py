"""Errors become events and propagate (ADR 0021, decisions 8-9; the simulator specification in online supplement S4 sections
6-7), with the traces of V12: one injected error moves only the state its mechanism names.

Every check here is exact. Traces run on a quiet synthetic instance (every error rate 0, no propagation, no
E4 documents), with two chains in one pass: one keeps the injected error, the other is error-free.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from sim_helpers import LINKS, POS, TASKS, catalogue_instance, plan  # noqa: E402  (puts src on the path)
from allocation import M0, M1, M3, M4  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.events import (DYNAMIC_LINKS, EFFECTS, MECHANISM, case_share, cost_basis,  # noqa: E402
                               injection_matrix)
from simulation.inventory import E1, E2, E3  # noqa: E402
from simulation.run import simulate  # noqa: E402

QUIET = {"orders_truncated": 0, "e4_document_error": 0.0}
T0 = 21                      # inside week 4 (days 20-24); the review is on day 24; month 1 starts on day 20


def quiet_instance(**kw):
    inst = catalogue_instance(7, scarcity=3.0, quiet=True, **kw)
    return replace(inst, P=np.zeros_like(inst.P))


def snapshot(ch) -> dict:
    return dict(on_hand=ch.on_hand.copy(), backlog=ch.backlog_e1.copy(), due=ch.due.copy(), transit=ch.transit.copy(),
                late=ch.late.copy(), ip=ch.ip.copy(), order_adjust=ch.order_adjust.copy(),
                target_shift=ch.target_shift.copy(), supplier_shift=ch.supplier_shift.copy(),
                bias=ch.forecast.bias.copy(), dispatch=copy.deepcopy(ch.dispatch_delay),
                arrival=copy.deepcopy(ch.arrival_delay))


def differs(a, b) -> set:
    out = set()
    for k in a:
        if isinstance(a[k], np.ndarray):
            if not np.array_equal(a[k], b[k]):
                out.add(k)
        elif a[k] != b[k]:
            out.add(k)
    return out


def twin(inject, inst=None, values=None, months=4, days=None, modes=None, **switches):
    inst = inst if inst is not None else quiet_instance()
    cfg = build_config(values={**QUIET, **(values or {})}, **switches)
    snaps = {}

    def obs(t, chains, layer, engine):
        if days is None or t in days:
            snaps[t] = {name: snapshot(ch) for name, ch in chains.items()}

    res = simulate(inst, plan(inst, M0) if modes is None else modes, cfg, seed=3, months=months, inject=inject,
                   observer=obs, keep_chains=True, trace=True)
    return inst, cfg, res, snaps


# ---- the tables ---------------------------------------------------------------------------------
def test_mechanism_table_is_the_adr_table():
    assert sorted(MECHANISM) == sorted(TASKS)
    assert Counter(MECHANISM.values()) == {"A": 4, "B": 1, "C": 5, "C'": 2, "D": 3, "E": 13, "F": 3, "G": 1,
                                           "H": 2, "I": 1}
    inst = catalogue_instance(0)
    dtype = dict(zip(inst.task_ids, inst.decision_type))
    assert {t for t, m in MECHANISM.items() if m == "E"} == {t for t, d in dtype.items()
                                                             if d in ("matching", "policy-decision")}
    assert {t for t, m in MECHANISM.items() if m == "A"} == {t for t, d in dtype.items() if d == "quantity"}
    assert set(EFFECTS) == {t for t, m in MECHANISM.items() if m in ("A", "B", "C", "H")} | {"E2-07", "E3-07"}
    assert {t for t in TASKS if cost_basis(t) == "none"} == {"E3-06", "E3-11"}
    assert {t for t in TASKS if cost_basis(t) == "S37"} == {"E1-02", "E2-04", "E3-04", "E3-08", "E1-01", "E3-07",
                                                           "E3-03", "E3-05"}


def test_nine_dynamic_and_thirty_injected_links():
    links = {(r["from_task"], r["to_task"]) for r in LINKS}
    assert len(links) == 39 and DYNAMIC_LINKS <= links and len(DYNAMIC_LINKS) == 9
    inst = catalogue_instance(1)
    base = injection_matrix(inst, build_config())
    allL = injection_matrix(inst, build_config(physical_at_L=True))
    assert np.count_nonzero(base) == 30 and np.count_nonzero(allL) == 39
    for a, b in DYNAMIC_LINKS:
        assert base[POS[a], POS[b]] == 0 and allL[POS[a], POS[b]] == inst.P[POS[a], POS[b]]


def test_case_share():
    inst, cfg = catalogue_instance(2), build_config()
    q = case_share(inst, cfg)
    assert np.allclose(q, cfg["mu_week"] * 4 * cfg["families"] / inst.V)


# ---- V12: traces of single events -----------------------------------------------------------------
def test_trace_order_line_error():
    inst, cfg, res, snaps = twin({T0: [("E1-02", 1, 1)]}, days={T0})
    a, b = snaps[T0]["all"], snaps[T0]["none"]
    assert differs(a, b) == {"order_adjust"}
    d = a["order_adjust"] - b["order_adjust"]
    q = case_share(inst, cfg)[POS["E1-02"]]
    assert np.count_nonzero(d) == 1 and min(abs(d[E1, 1] - s) for s in (q, -q, 9 * q)) < 1e-9
    week = 4
    dq = res.chains["all"].orders[week, E1] - res.chains["none"].orders[week, E1]
    assert dq[1] == pytest.approx(d[E1, 1], abs=1e-6) and np.allclose(np.delete(dq, 1), 0.0, atol=1e-6)
    assert np.array_equal(res.chains["all"].orders[:week], res.chains["none"].orders[:week])


def test_trace_forecast_bias_lasts_for_the_month():
    inst, cfg, res, snaps = twin({T0: [("E1-01", 2, 1)]}, days={T0, 39, 40})
    a, b = snaps[T0]["all"], snaps[T0]["none"]
    assert differs(a, b) == {"bias"}
    d = a["bias"] - b["bias"]
    s = cfg["forecast_case_bias"] * case_share(inst, cfg)[POS["E1-01"]]
    assert np.count_nonzero(d) == 1 and min(abs(d[2] - x) for x in (s, -s)) < 1e-9
    assert not np.array_equal(snaps[39]["all"]["bias"], snaps[39]["none"]["bias"])
    assert np.array_equal(snaps[40]["all"]["bias"], snaps[40]["none"]["bias"])     # reset at the month start


def test_trace_plan_shift_lasts_for_the_month():
    inst, cfg, res, snaps = twin({T0: [("E3-03", 0, 1)]}, days={T0, 39, 40})
    a, b = snaps[T0]["all"], snaps[T0]["none"]
    assert differs(a, b) == {"target_shift"}
    d = a["target_shift"] - b["target_shift"]
    s = cfg["plan_bias"] * cfg["mu_week"] * (cfg["lead_E3"] / 5) * cfg["families"] / inst.V[POS["E3-03"]]
    assert np.count_nonzero(d) == 1 and min(abs(d[E3, 0] - x) for x in (s, -s)) < 1e-9
    assert np.array_equal(snaps[40]["all"]["target_shift"], snaps[40]["none"]["target_shift"])


@pytest.mark.parametrize("task,k,delay", [("E2-01", E1, "doc_delay"), ("E2-08", E1, "doc_delay"),
                                          ("E2-07", E1, "carrier_delay"), ("E3-01", E2, "doc_delay"),
                                          ("E3-15", E2, "doc_delay")])
def test_trace_shipment_delay(task, k, delay):
    f = 0
    inst, cfg, res, snaps = twin({T0: [(task, f, 1)]}, months=3)
    q, extra = case_share(inst, cfg)[POS[task]], int(cfg[delay])
    a, b = snaps[T0]["all"], snaps[T0]["none"]
    assert differs(a, b) == {"dispatch"}
    assert a["dispatch"][k][f] == [[pytest.approx(q), extra]]
    t1 = next(t for t in sorted(snaps) if t > T0 and not snaps[t]["all"]["dispatch"][k][f])
    a, b = snaps[t1]["all"], snaps[t1]["none"]
    assert differs(a, b) <= {"transit"}
    dT = a["transit"] - b["transit"]
    assert np.allclose(np.delete(dT, f, axis=2), 0.0) and np.allclose(np.delete(dT, k, axis=0), 0.0)
    days = np.arange(dT.shape[1])
    assert dT[k, :, f].sum() == pytest.approx(0.0, abs=1e-6)
    assert (days * dT[k, :, f]).sum() == pytest.approx(q * extra, rel=1e-9)   # q units, each `extra` days later


@pytest.mark.parametrize("task,delay", [("E3-09", "clearance_delay"), ("E3-05", "production_delay")])
def test_trace_receipt_delay(task, delay):
    f = 1
    inst, cfg, res, snaps = twin({T0: [(task, f, 1)]}, months=3)
    q, extra = case_share(inst, cfg)[POS[task]], int(cfg[delay])
    a, b = snaps[T0]["all"], snaps[T0]["none"]
    assert differs(a, b) == {"arrival"}
    assert a["arrival"][E3][f] == [[pytest.approx(q), extra]]
    t1 = next(t for t in sorted(snaps) if t > T0 and not snaps[t]["all"]["arrival"][E3][f])
    late_all, late_none = snaps[t1]["all"]["late"], snaps[t1]["none"]["late"]
    assert not late_none.any()
    assert late_all[E3, :, f].sum() == pytest.approx(q) and late_all[E3, t1 + extra, f] == pytest.approx(q)
    assert np.count_nonzero(late_all) == 1


def test_trace_supplier_share_expires():
    values = {"supplier_shift_months": 1}
    due = T0 + 20
    inst, cfg, res, snaps = twin({T0: [("E3-07", 3, 2)]}, values=values, days={T0, due - 1, due})
    a, b = snaps[T0]["all"], snaps[T0]["none"]
    assert differs(a, b) == {"supplier_shift"}
    share = 2 * cfg["families"] / (inst.V[POS["E3-07"]] * 1)
    d = a["supplier_shift"] - b["supplier_shift"]
    assert d[3] == pytest.approx(share) and np.count_nonzero(d) == 1
    assert snaps[due - 1]["all"]["supplier_shift"][3] == pytest.approx(share)
    assert np.array_equal(snaps[due]["all"]["supplier_shift"], snaps[due]["none"]["supplier_shift"])


@pytest.mark.parametrize("task", ["E2-09", "E3-16", "E2-02", "E2-03", "E3-02", "E1-03", "E3-12", "E3-13",
                                  "E3-10", "E3-06", "E3-11"])
def test_trace_cost_only_mechanisms_move_no_state(task):
    inst, cfg, res, snaps = twin({T0: [(task, 2, 1)]}, months=3)
    for t in snaps:
        assert not differs(snaps[t]["all"], snaps[t]["none"])
    j = POS[task]
    cost = res.chains["all"].event_cost_task[1]
    expected = 0.0 if task in ("E3-06", "E3-11") else inst.L[j]
    assert cost[j] == pytest.approx(expected) and np.count_nonzero(cost) == (0 if expected == 0 else 1)
    assert not res.chains["none"].event_cost_task.any()


@pytest.mark.parametrize("task", ["E2-01", "E3-01", "E3-09", "E3-05"])
def test_a_delay_saves_no_holding_cost(task):
    """Holding is charged on every good an echelon owns (ADR 0021, the authors' decision of 2026-11-21):
    a delay moves goods from usable stock to the pipeline, so in a well-stocked chain the total holding is
    unchanged, while the usable stock alone would have shown a saving."""
    inst, cfg, res, snaps = twin({T0: [(task, 0, 1)]}, months=4, days=set())
    a, b = res.chains["all"], res.chains["none"]
    usable = (a.holding - b.holding).sum()
    total = (a.holding + a.pipeline - b.holding - b.pipeline).sum()
    assert usable < -1e-6                                          # the usable stock is lower while goods are late
    assert abs(total) <= 1e-9 * (b.holding + b.pipeline).sum()      # but the goods are still owned
    assert np.allclose(a.backorder_e1, b.backorder_e1, rtol=1e-9) and np.allclose(a.backorder_internal,
                                                                             b.backorder_internal, rtol=1e-9)


def test_physical_mechanism_costs_handling_or_L():
    inst, cfg, res, snaps = twin({T0: [("E1-02", 0, 1), ("E2-01", 0, 1)]}, months=2, days={T0})
    cost = res.chains["all"].event_cost_task[1]
    assert cost[POS["E1-02"]] == pytest.approx(cfg["handling_cost"])
    assert cost[POS["E2-01"]] == pytest.approx(inst.L[POS["E2-01"]])


def test_physical_at_L_prices_at_L_and_moves_no_state():
    inject = {T0: [(t, 0, 1) for t in ("E1-02", "E1-01", "E2-01", "E3-07", "E3-03", "E3-05", "E3-06")]}
    inst, cfg, res, snaps = twin(inject, months=3, physical_at_L=True)
    for t in snaps:
        assert not differs(snaps[t]["all"], snaps[t]["none"])
    cost = res.chains["all"].event_cost_task[1]
    for t, *_ in inject[T0]:
        assert cost[POS[t]] == pytest.approx(inst.L[POS[t]])


# ---- propagation ----------------------------------------------------------------------------------
def linked_instance(pairs, **kw):
    inst = quiet_instance(**kw)
    P = np.zeros_like(inst.P)
    for a, b in pairs:
        P[POS[a], POS[b]] = 1.0
    return replace(inst, P=P)


def completions(inst, cfg, modes, inject, months=3):
    done = {}

    def obs(t, chains, layer, engine):
        done[t] = layer.auto_today + layer.pool_today

    res = simulate(inst, modes, cfg, seed=4, months=months, inject=inject, observer=obs, trace=True)
    return res, done


def test_induced_errors_join_a_later_cohort_and_keep_their_origin():
    inst = linked_instance([("E2-01", "E2-02"), ("E2-02", "E2-03")])
    cfg = build_config(values=QUIET)
    res, done = completions(inst, cfg, plan(inst, M0), {T0: [("E2-01", 3, 2)]})
    tr = res.trace
    assert tr is not None and tr[0] == (T0, POS["E2-01"], POS["E2-01"], 3, 2)
    t1 = next(t for t in sorted(done) if t > T0 and done[t][POS["E2-02"]] > 0)
    t2 = next(t for t in sorted(done) if t > t1 and done[t][POS["E2-03"]] > 0)
    assert tr[1:] == [(t1, POS["E2-02"], POS["E2-01"], 3, 2), (t2, POS["E2-03"], POS["E2-01"], 3, 2)]
    # the cost of the chain of errors is attributed to its origin
    origin = res.chains["all"].event_cost_origin.sum(axis=0)
    assert origin[POS["E2-01"]] == pytest.approx(2 * (inst.L[POS["E2-01"]] + inst.L[POS["E2-02"]]
                                                      + inst.L[POS["E2-03"]]))
    assert np.count_nonzero(origin) == 1


def test_dynamic_links_inject_only_under_physical_at_L():
    inst = linked_instance([("E1-01", "E1-02")])
    inject = {T0: [("E1-01", 0, 1)]}
    base, _ = completions(inst, build_config(values=QUIET), plan(inst, M0), inject)
    assert base.trace is not None and {e[1] for e in base.trace} == {POS["E1-01"]}
    allL, _ = completions(inst, build_config(values=QUIET, physical_at_L=True), plan(inst, M0), inject)
    assert allL.trace is not None and {e[1] for e in allL.trace} == {POS["E1-01"], POS["E1-02"]}


@pytest.mark.parametrize("mode,caught", [(M3, True), (M0, True), (M4, False), (M1, False)])
def test_interception_by_mode(mode, caught):
    inst = linked_instance([("E2-01", "E2-02")], beta0=0.0)
    j = POS["E2-02"]
    inst.pi[j] = 1.0                 # M4: the agent completes every case
    inst.phi[j] = 1.0                # M1: the rule covers every case
    modes = plan(inst, M0)
    modes[j] = mode
    cfg = build_config(values=QUIET, interception=True)
    res, _ = completions(inst, cfg, modes, {T0: [("E2-01", 0, 3)]})
    assert res.trace is not None
    reached = sum(e[4] for e in res.trace if e[1] == j)
    assert reached == (0 if caught else 3)
    plain, _ = completions(inst, build_config(values=QUIET), modes, {T0: [("E2-01", 0, 3)]})
    assert plain.trace is not None and sum(e[4] for e in plain.trace if e[1] == j) == 3


def test_e4_documents_enter_three_tasks_with_origin_E4():
    inst = quiet_instance()
    n = inst.n
    engines = []

    def obs(t, chains, layer, engine):
        if not engines:
            engines.append(engine)

    cfg = build_config(values={**QUIET, "e4_document_error": 1.0})
    res = simulate(inst, plan(inst, M0), cfg, seed=5, months=2, observer=obs, trace=True)
    assert res.trace is not None and res.layer is not None
    targets = {POS[t] for t in ("E3-09", "E3-12", "E3-14")}
    assert {e[1] for e in res.trace} == targets and {e[2] for e in res.trace} == {n}
    arrivals = res.layer.stats["arrivals"][POS["E3-09"]]
    pending = engines[0].pending
    for j in targets:
        assert sum(e[4] for e in res.trace if e[1] == j) + pending[j, n].sum() == arrivals
    none = simulate(inst, plan(inst, M0), build_config(values=QUIET), seed=5, months=2, trace=True)
    assert none.trace == []
