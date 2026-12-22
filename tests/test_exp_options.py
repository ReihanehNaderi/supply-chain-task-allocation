"""Stage 9 options added to the model code (ADR 0022, part 1): a per-task hardness factor m of the
reviewer (sensitivity case 12), the load-dependent manual error (case 13) and planning options passed to
every planning set (human_D, decision 2). With each option off, every output is bitwise unchanged.
Synthetic instances only (ADR 0021, decision 16)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim_helpers import catalogue_instance, mixed_plan, plan  # noqa: E402  (puts src on the path)
from test_sim_run import flat  # noqa: E402
from allocation import M0, M3  # noqa: E402
from allocation.core import Reviewer, hardness, mode_errors, reviewer_r_o  # noqa: E402
from allocation.milp import solve  # noqa: E402
from allocation.policies import POLICY_NAMES, all_policies, policy_plan  # noqa: E402
from allocation.scenarios import planning  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.run import simulate  # noqa: E402

SHORT = {"warmup_months": 2, "measured_months": 4}


def same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k


# ---- the per-task hardness factor m (case 12) ------------------------------------------------------
def test_hardness_scalar_and_per_task():
    rv = Reviewer("derived", 0.3, 0.2, 0.8, 0.7, 1.8)
    assert hardness(rv) == 1.8
    assert np.array_equal(hardness(rv, 3), [1.8, 1.8, 1.8])
    rt = replace(rv, m_task=(1.0, 2.0, 3.0))
    assert np.array_equal(hardness(rt), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        hardness(rt, 4)


def test_reviewer_uniform_m_task_equals_scalar():
    rv = Reviewer("derived", 0.3, 0.2, 0.8, 0.7, 1.8)
    q = np.array([0.01, 0.2, 0.6, 0.9])
    rt = replace(rv, m_task=(1.8,) * 4)
    for a, b in zip(reviewer_r_o(q, 0.7, rv), reviewer_r_o(q, 0.7, rt)):
        assert np.array_equal(a, b)


def test_reviewer_single_task_explicit_m():
    rv = Reviewer("derived", 0.3, 0.2, 0.8, 0.7, 1.8, m_task=(1.0, 3.0))
    r, o = reviewer_r_o(np.array([0.2]), 0.5, rv, m=3.0)
    assert r[0] == pytest.approx((1 - 0.6) * 0.5) and o[0] == pytest.approx(0.1)
    r_all, _ = reviewer_r_o(np.array([0.2, 0.2]), 0.5, rv)
    assert r_all[0] == pytest.approx((1 - 0.2) * 0.5) and r_all[1] == pytest.approx((1 - 0.6) * 0.5)


def test_m_task_changes_only_the_tasks_it_sets():
    inst = catalogue_instance(5)
    m = np.full(inst.n, inst.rv.m)
    m[:3] = 1.0
    rt = replace(inst.rv, m_task=tuple(m))
    q, d = inst.eH, 0.6
    a, b = reviewer_r_o(q, d, inst.rv), reviewer_r_o(q, d, rt)
    assert np.array_equal(a[0][3:], b[0][3:]) and np.array_equal(a[1], b[1])
    assert (b[0][:3] >= a[0][:3]).all()                        # m = 1 makes review catch more
    e = mode_errors(inst.eH, inst.eR, inst.eAI, inst.eA, 0.5, 0.1, 0.5, 0.1, inst.phi, inst.pi, q, d, rt)
    assert e.shape == (inst.n, 6)


def test_uniform_m_task_leaves_plan_and_simulation_unchanged():
    inst = catalogue_instance(11, scarcity=0.7)
    alt = replace(inst, rv=replace(inst.rv, m_task=(float(inst.rv.m),) * inst.n))
    assert alt.hash() != inst.hash()                         # the option is part of the instance
    a, b = solve(inst, planning(inst, q=60, seed=1)), solve(alt, planning(alt, q=60, seed=1))
    assert np.array_equal(a["modes"], b["modes"]) and a["objective"] == b["objective"]
    modes = mixed_plan(inst)
    modes[np.flatnonzero(inst.feasible[:, M3])[:8]] = M3
    cfg = build_config(values=SHORT, interception=True)
    ra, rb = simulate(inst, modes, cfg, seed=4, months=6), simulate(alt, modes, cfg, seed=4, months=6)
    same(flat(ra), flat(rb))


def test_m_task_with_a_regime():
    """Scenario v evaluates the reviewer on the exposed tasks only, so a per-task m must follow them (found by
    the dress rehearsal: the sensitivity case 12 failed to plan with the classification regime)."""
    from sim_helpers import with_regime
    inst = with_regime(catalogue_instance(11, scarcity=0.7))
    alt = replace(inst, rv=replace(inst.rv, m_task=(float(inst.rv.m),) * inst.n))
    a, b = planning(inst, q=60, seed=1), planning(alt, q=60, seed=1)
    assert np.array_equal(a.m3x, b.m3x) and np.array_equal(a.m3u, b.m3u)      # uniform m: bit for bit
    doc = replace(inst, rv=replace(inst.rv, m_task=tuple(1.0 if i % 3 == 0 else float(inst.rv.m)
                                                         for i in range(inst.n))))
    s = planning(doc, q=60, seed=1)
    assert s.m3x.shape == a.m3x.shape and not np.array_equal(s.m3u, a.m3u)
    assert solve(doc, s)["status"] == 0


# ---- the load-dependent manual error (case 13) ------------------------------------------------------
def test_manual_load_off_is_the_default():
    assert build_config().manual_load is False


def test_manual_load_no_effect_below_rho0():
    inst = catalogue_instance(3, scarcity=50.0)              # an ample pool: the load stays far below rho0
    modes = plan(inst, M0)
    ra = simulate(inst, modes, build_config(values=SHORT), seed=2, months=6)
    rb = simulate(inst, modes, build_config(values=SHORT, manual_load=True), seed=2, months=6)
    assert max(float(np.max(p["rho"])) for p in rb.pools) < inst.rv.rho0
    same(flat(ra), flat(rb))


def test_manual_load_raises_person_errors_only():
    inst = catalogue_instance(3, scarcity=0.25)              # a tight pool: the load exceeds rho0
    modes = mixed_plan(inst)
    modes[np.flatnonzero(inst.feasible[:, M3])[:6]] = M3
    ra = simulate(inst, modes, build_config(values=SHORT), seed=2, months=6)
    rb = simulate(inst, modes, build_config(values=SHORT, manual_load=True), seed=2, months=6)
    assert max(float(np.max(p["rho"])) for p in rb.pools) > inst.rv.rho0
    # the pool is untouched by person errors, so the load path and every review outcome are identical
    for k in ("m3_wrong", "m3_caught", "m3_correct", "m3_overridden", "pool_hours", "arrivals"):
        assert np.array_equal(ra.stats[k], rb.stats[k]), k
    for p, q_ in zip(ra.pools, rb.pools):
        assert np.array_equal(p["rho"], q_["rho"])
    # person errors can only rise (the same uniforms against a larger error probability)
    assert (rb.stats["err_done"] >= ra.stats["err_done"]).all()
    assert rb.stats["err_done"].sum() > ra.stats["err_done"].sum()
    assert rb.meta["switches"]["manual_load"] is True


def test_manual_load_multiplier_on_one_item():
    from simulation.cases import CaseLayer
    from simulation.pool import WorkItem
    inst = catalogue_instance(3)
    modes = plan(inst, M0)
    layer = CaseLayer(inst, modes, build_config(values=SHORT), seed=1)
    u = np.linspace(0.0, 0.999, 1000)
    item = WorkItem(task=0, day=0, kind="human", h=0.1, n=1000, fam=np.zeros(1000, dtype=int), u=u, wrong=None,
                    e_h=0.05, gating=False)
    layer.complete(item, 0, 1000, 1.0, eh_mult=1.0)
    base = layer.stats["err_done"][0]
    layer.complete(item, 0, 1000, 1.0, eh_mult=2.0)
    assert base == np.count_nonzero(u < 0.05)
    assert layer.stats["err_done"][0] - base == np.count_nonzero(u < 0.10)


# ---- planning options for every planning set (decision 2) -------------------------------------------
def test_all_policies_order_and_subset():
    inst = catalogue_instance(7, scarcity=0.8)
    sset = planning(inst, q=40, seed=1)
    allp = all_policies(inst, sset, 40, 1)
    assert tuple(allp) == POLICY_NAMES
    for name in ("P2", "P5-r", "P6", "P8"):
        assert np.array_equal(policy_plan(name, inst, sset, 40, 1)["modes"], allp[name]["modes"])
    with pytest.raises(ValueError):
        policy_plan("P9", inst, sset, 40, 1)


def test_plan_kw_reaches_the_internal_planning_sets():
    inst = catalogue_instance(7, scarcity=0.8)
    kw = {"human_D": True}
    blind = replace(inst, P=np.zeros_like(inst.P))
    want = solve(blind, planning(blind, q=40, seed=1, **kw))
    got = policy_plan("P7-p", inst, planning(inst, q=40, seed=1, **kw), 40, 1, plan_kw=kw)
    assert np.array_equal(got["modes"], want["modes"]) and got["objective"] == want["objective"]
    assert not np.array_equal(planning(blind, q=40, seed=1, **kw).base, planning(blind, q=40, seed=1).base)
    want_c = solve(inst, planning(inst, q=40, seed=1, independent=True, **kw))
    got_c = policy_plan("P8-c", inst, planning(inst, q=40, seed=1, **kw), 40, 1, plan_kw=kw)
    assert np.array_equal(got_c["modes"], want_c["modes"]) and got_c["objective"] == want_c["objective"]
