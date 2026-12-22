"""The day loop (ADR 0021, decisions 2-14; the simulator specification in online supplement S4): V9 (determinism and
common random numbers), the lockstep chains, degenerate checks and the accounting. Every check is exact.
Synthetic instances only (ADR 0021, decision 16)."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from sim_helpers import POS, TASKS, catalogue_instance, mixed_plan, plan, with_regime  # noqa: E402  (puts src on the path)
from allocation import M0, M3  # noqa: E402
from simulation import metrics  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.events import NO_DIRECT_COST, Variant, cost_basis, unit_costs  # noqa: E402
from simulation.run import ERROR_FREE, POLICY, simulate  # noqa: E402
from simulation.scenarios import Scenario  # noqa: E402

MONTHS = 14          # 12 warm-up months and 2 measured months
W12 = {"warmup_months": 12}                    # these tests state their warm-up; the base S03 is 24 (R3)


def flat(res) -> dict:
    """Every array of a result, by a path name (for bitwise comparison)."""
    out = {}
    for f in fields(res):
        v = getattr(res, f.name)
        if isinstance(v, np.ndarray):
            out[f.name] = v
        elif f.name == "stats":
            out.update({f"stats.{k}": a for k, a in v.items()})
        elif f.name == "pools":
            for p, d in enumerate(v):
                out.update({f"pool{p}.{k}": np.asarray(a) for k, a in d.items()})
        elif f.name == "chains":
            for name, rec in v.items():
                for g in fields(rec):
                    a = getattr(rec, g.name)
                    if isinstance(a, np.ndarray):
                        out[f"{name}.{g.name}"] = a
    return out


def same(a: dict, b: dict, keys=None) -> list:
    keys = keys if keys is not None else a.keys()
    return [k for k in keys if not np.array_equal(a[k], b[k])]


@pytest.fixture(scope="module")
def inst():
    return catalogue_instance(11, scarcity=0.7)


def test_V9_same_seed_is_bitwise_equal(inst):
    cfg = build_config()
    modes = mixed_plan(inst)
    a, b = (simulate(inst, modes, cfg, seed=21, months=MONTHS, trace=True) for _ in range(2))
    fa, fb = flat(a), flat(b)
    assert fa.keys() == fb.keys() and not same(fa, fb)
    assert a.trace == b.trace and a.meta == b.meta
    c = simulate(inst, modes, cfg, seed=22, months=MONTHS)
    assert same(fa, flat(c))                                   # another seed is another replication


def test_V9_plans_share_demand_and_arrivals(inst):
    cfg = build_config()
    a = simulate(inst, plan(inst, M0), cfg, seed=5, months=MONTHS)
    b = simulate(inst, mixed_plan(inst), cfg, seed=5, months=MONTHS)
    assert np.array_equal(a.demand, b.demand)
    assert np.array_equal(a.stats["arrivals"], b.stats["arrivals"])
    assert a.layer is not None and b.layer is not None and np.array_equal(a.layer.A_cum, b.layer.A_cum)
    assert not np.array_equal(a.pools[0]["arrived"], b.pools[0]["arrived"])   # the plans differ in pool work


def test_lockstep_chains_equal_separate_runs(inst):
    cfg = build_config()
    modes = mixed_plan(inst)
    pair = flat(simulate(inst, modes, cfg, seed=8, months=MONTHS))
    alone_none = flat(simulate(inst, modes, cfg, seed=8, months=MONTHS, variants=(ERROR_FREE,)))
    alone_all = flat(simulate(inst, modes, cfg, seed=8, months=MONTHS, variants=(POLICY,)))
    for name, alone in (("none", alone_none), ("all", alone_all)):
        keys = [k for k in alone if k.startswith(name + ".")]
        assert keys and not same(pair, alone, keys)
    shared = [k for k in alone_none if "." not in k or k.startswith(("stats.", "pool"))]
    assert not same(pair, alone_none, shared)


def test_no_errors_means_no_loss():
    inst = catalogue_instance(12, quiet=True)
    cfg = build_config(values={"e4_document_error": 0.0})
    res = simulate(inst, mixed_plan(inst), cfg, seed=3, months=MONTHS)
    a, b = res.chains["all"], res.chains["none"]
    for f in ("orders", "received", "served", "lost", "holding", "pipeline", "backorder_e1", "backorder_internal"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    assert not a.event_count_task.any() and not metrics.loss(res).any()


def test_physical_at_L_loss_is_L_times_errors(inst):
    cfg = build_config(physical_at_L=True)
    res = simulate(inst, mixed_plan(inst), cfg, seed=4, months=MONTHS)
    a, b = res.chains["all"], res.chains["none"]
    for f in ("orders", "received", "served", "holding", "pipeline", "backorder_e1", "backorder_internal"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    assert a.event_count_task.sum() > 0
    assert np.allclose(a.event_cost_task, a.event_count_task * inst.L[None, :])
    assert np.allclose(res.total("all") - res.total("none"), a.event_cost)
    # propagated losses are attributed to their origins without loss or gain
    assert np.allclose(a.event_cost_origin.sum(axis=1), a.event_cost)


@pytest.mark.parametrize("values", [{}, {"orders_truncated": 0}, {"e1_backorders": 0}])
def test_inventory_position_identity_every_day(inst, values):
    cfg = build_config(values=values)
    variants = (POLICY, ERROR_FREE, Variant("e1", keep=["E1-02", "E1-01"], propagate=False))
    simulate(inst, mixed_plan(inst), cfg, seed=6, months=8, variants=variants, check_every=1)


def test_variant_keep_sets(inst):
    cfg = build_config()
    variants = (POLICY, Variant("own", keep=TASKS + ["E4"], propagate=False), Variant("e4", keep=["E4"]))
    res = simulate(inst, mixed_plan(inst), cfg, seed=9, months=MONTHS, variants=variants)
    own = res.chains["own"].event_cost_origin
    allc = res.chains["all"].event_cost_origin
    assert not own[:, -1].any()                                  # no propagation: E4 induces nothing
    assert np.all(own[:, :-1] <= allc[:, :-1] + 1e-9)
    e4 = res.chains["e4"].event_cost_origin
    assert np.allclose(e4[:, :-1], 0.0) and np.allclose(e4[:, -1], allc[:, -1])


def test_two_pools_are_independent(inst):
    cfg = build_config()
    pools = [[t for t in TASKS if not t.startswith("E3")], [t for t in TASKS if t.startswith("E3")]]
    modes = mixed_plan(inst)
    a = simulate(inst, modes, cfg, seed=7, months=6, pools=pools)
    heavy = inst.h0.copy()
    e3 = np.array([t.startswith("E3") for t in TASKS])
    heavy[e3] *= 5.0
    b = simulate(replace(inst, h0=heavy, hR=np.where(e3, inst.hR * 5.0, inst.hR)), modes, cfg, seed=7, months=6,
                 pools=pools)
    for k in ("delta", "rho", "arrived", "regular", "overtime", "capacity"):
        assert np.array_equal(a.pools[0][k], b.pools[0][k])
    assert not np.array_equal(a.pools[1]["arrived"], b.pools[1]["arrived"])
    assert a.pools[0]["H"] == pytest.approx(inst.s_pool * np.sum(inst.V[~e3] * inst.h0[~e3]))


def test_costs_add_up(inst):
    cfg = build_config(values={"delay_cost_share": 0.01, **W12})
    inst = replace(inst, s_pool=0.25)             # a scarce pool, so that work waits
    modes = mixed_plan(inst)
    res = simulate(inst, modes, cfg, seed=10, months=MONTHS)
    assert np.allclose(res.fixed, inst.F[np.arange(inst.n), modes].sum())
    assert np.allclose(res.wages_regular, inst.w * res.hours_regular)
    assert np.allclose(res.wages_overtime, inst.w * cfg["overtime_premium"] * res.hours_overtime)
    reg = np.asarray(res.pools[0]["regular"]).reshape(MONTHS, -1).sum(axis=1)
    assert np.allclose(res.hours_regular, reg)
    assert res.layer is not None
    assert res.opcost.sum() == pytest.approx(res.layer.stats["opcost"].sum())
    assert res.delay_cost.sum() > 0
    rec = res.chains["all"]
    parts = (res.fixed + res.opcost + res.wages_regular + res.wages_overtime + res.delay_cost + rec.event_cost
             + rec.holding + rec.pipeline + rec.backorder_e1 + rec.backorder_internal + rec.lost_cost)
    assert rec.pipeline.min() > 0                                  # goods are always on their way
    assert np.allclose(res.total("all"), parts)
    assert np.array_equal(res.measured, np.arange(MONTHS) >= 12)


def test_run_records_its_configuration(inst):
    cfg = build_config(interception=True)
    modes = plan(inst, M3)
    res = simulate(inst, modes, cfg, seed=1, months=13)
    m = res.meta
    assert m["instance"] == inst.hash() and m["modes"] == modes.tolist() and m["seed"] == 1
    assert m["switches"]["interception"] is True and m["config"]["mu_week"] == cfg["mu_week"]
    assert m["variants"] == [("all", "all", True), ("none", "none", True)]
    assert POS["E3-09"] in range(inst.n)


# ---- the two cost bases (ADR 0021) ----------------------------------------------
def test_base_basis_is_the_recorded_event_cost(inst):
    """The base basis is the run's own event cost, bit for bit."""
    cfg = build_config(values=W12)
    res = simulate(inst, mixed_plan(inst), cfg, seed=5, months=MONTHS)
    a = res.chains["all"]
    assert a.event_count_task.sum() > 0
    assert np.array_equal(res.event_cost("all", "base"), a.event_cost)
    parts = (res.shared_cost() + a.event_cost + a.holding + a.pipeline + a.backorder_e1 + a.backorder_internal
             + a.lost_cost)
    assert np.array_equal(res.total("all"), parts)
    assert np.array_equal(res.total("all", "base"), res.total("all"))
    with pytest.raises(ValueError):
        res.total("all", "S37")


def test_L_basis_reprices_only_the_direct_cost(inst):
    cfg = build_config(values=W12)
    res = simulate(inst, mixed_plan(inst), cfg, seed=5, months=MONTHS)
    a = res.chains["all"]
    unit = unit_costs(inst, cfg)
    # without an episode the stakes are 1: the weighted counts are the counts
    assert np.array_equal(a.event_staked_task, a.event_count_task)
    gap = res.total("all", "L") - res.total("all")
    assert np.allclose(gap, a.event_count_task @ (inst.L - unit), rtol=1e-12, atol=1e-6)
    # only the tasks the base prices at S37 or not at all change
    moved = [t for t in inst.task_ids if cost_basis(t) != "L"]
    assert set(moved) >= set(NO_DIRECT_COST) and len(moved) == 10
    for i, t in enumerate(inst.task_ids):
        if cost_basis(t) == "L":
            assert unit[i] == inst.L[i]
    # the physical state and the error-free chain do not depend on the basis
    assert np.array_equal(res.total("none", "L"), res.total("none"))
    assert res.measured.sum() == 2
    assert np.allclose(metrics.loss(res, basis="L") - metrics.loss(res), gap[res.measured])


def test_L_basis_carries_the_stakes_of_an_episode():
    inst = with_regime(catalogue_instance(3, scarcity=5.0), chi=1.0, eta=0.5)
    cfg = build_config(values={"warmup_months": 2, "measured_months": 4, "shock_month": 1})
    res = simulate(inst, mixed_plan(inst), cfg, Scenario("regime"), seed=2, months=6)
    a = res.chains["all"]
    unit = unit_costs(inst, cfg)
    assert res.episode_month.any()
    ep = res.episode_month
    assert np.any(a.event_staked_task[ep] > a.event_count_task[ep])            # exposed errors weigh 1 + eta
    assert np.array_equal(a.event_staked_task[~ep], a.event_count_task[~ep])
    assert np.allclose(a.event_cost_task, a.event_staked_task * unit[None, :], rtol=1e-12, atol=1e-9)
    assert np.allclose(res.event_cost("all", "L"), a.event_staked_task @ inst.L, rtol=1e-12)


def test_bases_agree_under_physical_at_L(inst):
    cfg = build_config(physical_at_L=True)
    res = simulate(inst, mixed_plan(inst), cfg, seed=4, months=MONTHS)
    assert np.allclose(res.total("all", "L"), res.total("all"), rtol=1e-12)
