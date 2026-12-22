"""Case layer and pool of the simulator: checks V4-V6 of ADR 0021 decision 15 (the simulator specification in online supplement S4 sections
4-5). Synthetic instances only (ADR 0021, decision 16).

Expected values come from the independent `tests/reference/formulas.py`, which never imports src.

Accuracy rules, fixed before the first run (ADR 0021, "Found while coding"):
- V4 "each realised error rate within +-3 SE" is read per mode: the errors of a mode pooled over the tasks
  are within 3 SE of their expectation sum_i n_i p_i (SE from the Bernoulli variances, given the arrivals).
  Each task is also checked, at the Bonferroni bound of the same family-wise level (0.27%) over all
  task-mode comparisons, so that many comparisons do not fail by chance. A failure is investigated, never
  reseeded away.
- The share of cases sent to the pool is checked the same way; hours per pool case are exact.
- V5: errors at e^H by the same rule; the realised mean load within +-1% of sum V h0 / H.
- V6: exact statements (zero capacity, a perfect AI, delta = 1 with q = 0).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from allocation_helpers import params_of, synthetic  # noqa: E402  (puts src on the path)
from reference import formulas as ref  # noqa: E402
from allocation import M0, M1, M2A, M2B, M3, M4, MODES  # noqa: E402
from allocation.core import Reviewer  # noqa: E402
from simulation.cases import CaseLayer, run_cases  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.factors import fixed_rates  # noqa: E402
from simulation.pool import Pool, WorkItem  # noqa: E402

FAMILYWISE = 0.0027                  # the two-sided level of 3 SE
AMPLE = 1e9                          # hours a day: an ample pool


def bonferroni(k: int) -> float:
    return float(norm.ppf(1 - FAMILYWISE / (2 * k)))


def expected_error(par, i, mode, d):
    """Error probability per case at the base AI and agent errors and review quality d (the model of article Section 3 and online supplement S1)."""
    if mode == "M3":
        q, e = par["eH"][i], par["eAI"][i]
        r = (1 - min(1.0, par["m"] * q)) * d
        o = q * d
        return e * (1 - r) + (1 - e) * o
    return ref.case_error(par, i, mode, par["eAI"][i], par["eA"][i])


def pool_share(par, i, mode):
    """Share of cases that need pool work."""
    if mode in ("M0", "M3"):
        return 1.0
    if mode == "M1":
        return 1 - par["phi"][i]
    if mode == "M4":
        return 1 - par["pi"][i]
    f = par["f_a"] if mode == "M2a" else par["f_b"]
    t = ref.catch_share(par["A"][i], f)
    e = par["eAI"][i]
    return e * t + (1 - e) * f


def check_counts(obs, n, p, k_total):
    """Pooled 3-SE rule and per-task Bonferroni rule. Returns the pooled z."""
    obs, n, p = map(np.asarray, (obs, n, p))
    var = n * p * (1 - p)
    zb = bonferroni(k_total)
    for o_, n_, p_, v_ in zip(obs, n, p, var):
        if v_ == 0:
            assert o_ == pytest.approx(n_ * p_)
        else:
            assert abs(o_ - n_ * p_) <= zb * np.sqrt(v_), (o_, n_ * p_, np.sqrt(v_))
    if var.sum() == 0:
        assert obs.sum() == pytest.approx((n * p).sum())
        return 0.0
    z = (obs.sum() - (n * p).sum()) / np.sqrt(var.sum())
    assert abs(z) <= 3.0, z
    return float(z)


# ---- V4 ----------------------------------------------------------------------------------------

def test_V4_each_mode_at_a_fixed_month_and_ample_pool():
    inst = synthetic(8, 21)
    par = params_of(inst)
    cfg = build_config()
    days = 3000
    d_ample = ref.review_quality(par, 0.0)
    k_total = len(MODES) * inst.n
    for m, name in enumerate(MODES):
        res = run_cases(inst, np.full(inst.n, m), cfg, days, seed=4, rates=fixed_rates(inst), capacity=AMPLE,
                        check_feasible=False)
        layer, pool = res["layer"], res["pool"]
        st = layer.stats
        assert np.allclose(pool.delta, d_ample)                          # ample pool: delta(0)
        assert np.array_equal(layer.A_cum, layer.C_cum)                  # every case done the same day
        n = st["arrivals"]
        p = np.array([expected_error(par, i, name, d_ample) for i in range(inst.n)])
        check_counts(st["err_now"] + st["err_done"], n, p, k_total)
        s = np.array([pool_share(par, i, name) for i in range(inst.n)])
        check_counts(st["pool_cases"], n, s, k_total)
        h = inst.hR if m == M3 else inst.h0
        mon = n * inst.mu if m == M4 else 0.0
        assert np.allclose(st["pool_hours"], st["pool_cases"] * h + mon)
        if m in (M2A, M2B, M3):
            check_counts(st["ai_wrong"], n, inst.eAI, k_total)


# ---- V5 ----------------------------------------------------------------------------------------

def test_V5_all_manual_with_an_ample_pool():
    inst = synthetic(10, 8, scarcity=4.0)                                 # H = 4 sum V h0
    cfg = build_config()
    res = run_cases(inst, np.full(inst.n, M0), cfg, 6000, seed=5, d=1.0)
    layer, pool = res["layer"], res["pool"]
    st = layer.stats
    check_counts(st["err_now"] + st["err_done"], st["arrivals"], inst.eH, inst.n)
    expected_load = float(np.sum(inst.V * inst.h0) / inst.H)
    assert expected_load == pytest.approx(0.25)
    assert pool.utilisation() == pytest.approx(expected_load, rel=0.01)
    assert not st["err_now"].any()                                        # all-manual: errors on completion only


# ---- V6 ----------------------------------------------------------------------------------------

def test_V6_zero_capacity_every_delay_is_bounded_and_paid_as_overtime():
    inst = synthetic(6, 2)
    cfg = build_config()
    S18 = int(cfg["overtime_after"])
    days = 200
    res = run_cases(inst, np.full(inst.n, M0), cfg, days, seed=3, capacity=0.0)
    layer, pool = res["layer"], res["pool"]
    assert sum(pool.regular) == 0.0
    hist = pool.delay_hist
    assert hist[:, :S18].sum() == 0 and hist[:, S18 + 1:].sum() == 0    # every case waits exactly S18 days
    done = hist[:, S18]
    assert np.array_equal(done, layer.C_cum)
    assert sum(pool.overtime) == pytest.approx(float(np.sum(done * inst.h0)))
    assert np.allclose(pool.delta, 1.0 - inst.rv.beta_max)               # no capacity: the deepest dilution
    # what is still waiting arrived in the last S18 days
    assert pool.backlog() == pytest.approx(pool.backlog_recount())


def test_V6_a_perfect_AI_makes_no_AI_errors():
    inst = synthetic(8, 11)
    inst = replace(inst, eAI=np.zeros(inst.n), eA=np.zeros(inst.n))
    cfg = build_config()
    for m in (M2A, M2B, M3, M4):
        st = run_cases(inst, np.full(inst.n, m), cfg, 400, seed=6, rates=fixed_rates(inst), capacity=AMPLE,
                       check_feasible=False)["layer"].stats
        assert not st["ai_wrong"].any() and not st["m3_wrong"].any()
        assert not st["err_now"].any()                                    # automated errors are AI errors


def test_V6_full_review_quality_and_a_perfect_reviewer_catch_every_AI_error():
    inst = synthetic(8, 12)
    rv = Reviewer(version="derived", beta0=0.0, s=0.0, beta_max=0.0, rho0=0.5, m=2.0)
    inst = replace(inst, rv=rv, eH=np.zeros(inst.n))
    st = run_cases(inst, np.full(inst.n, M3), build_config(), 400, seed=7, rates=fixed_rates(inst),
                   capacity=AMPLE, check_feasible=False)["layer"].stats
    assert st["m3_wrong"].sum() > 0
    assert np.array_equal(st["m3_caught"], st["m3_wrong"])
    assert not st["m3_overridden"].any() and not st["err_done"].any()


# ---- common random numbers, queue mechanics --------------------------------------------------

def test_plans_see_the_same_cases():
    inst = synthetic(6, 13)
    cfg = build_config()
    a = CaseLayer(inst, np.full(inst.n, M0), cfg, seed=8, check_feasible=False)
    b = CaseLayer(inst, np.full(inst.n, M3), cfg, seed=8, check_feasible=False)
    r = fixed_rates(inst)
    for day in range(30):
        ia, ib = a.arrive(day, 1.0, r), b.arrive(day, 1.0, r)
        assert [x.task for x in ia] == [x.task for x in ib]
        for x, y in zip(ia, ib):                                          # same cases, same uniforms
            assert np.array_equal(x.fam, y.fam) and np.array_equal(x.u, y.u)
    assert np.array_equal(a.A_cum, b.A_cum)


def test_split_items_complete_every_case_once_and_the_backlog_is_exact():
    inst = synthetic(8, 14, scarcity=0.6)
    cfg = build_config()
    res = run_cases(inst, np.full(inst.n, M0), cfg, 300, seed=9)
    layer, pool = res["layer"], res["pool"]
    waiting = sum(it.n - it.done for q in pool.queues for it in q)
    assert layer.C_cum.sum() + waiting == layer.A_cum.sum()
    assert pool.backlog() == pytest.approx(pool.backlog_recount(), abs=1e-6)
    assert sum(pool.overtime) > 0                                         # overloaded: overtime is used
    assert pool.delay_hist[:, int(cfg["overtime_after"]) + 1:].sum() == 0


def test_realised_load_by_hand():
    cfg = build_config(values={"load_window": 3})
    rv = Reviewer(version="derived", beta0=0.2, s=1.0, beta_max=0.8, rho0=0.5, m=2.0)
    pool = Pool(cfg, rv, H_month=200.0, n_tasks=1)                       # 10 hours a day

    def item(day, hours):
        return WorkItem(task=0, day=day, kind="human", h=1.0, n=int(hours), fam=np.zeros(int(hours), int),
                        u=np.ones(int(hours)), wrong=None, e_h=0.0)

    arrivals = [30, 0, 0, 0, 0]
    for day, a in enumerate(arrivals):
        pool.add([item(day, a)] if a else [])
        pool.open_day(day)
        pool.work(day)
    # day 0: 30/10; day 1: 30/20; day 2: 30/30; day 3: the backlog of 20 at the end of day 0, nothing new, /30;
    # day 4: the backlog of 10 at the end of day 1 /30
    assert pool.rho == pytest.approx([3.0, 1.5, 1.0, 20 / 30, 10 / 30])
    assert pool.backlog_end == pytest.approx([20, 10, 0, 0, 0])
    assert pool.delta[0] == pytest.approx(1 - 0.8)                       # capped deference
    assert pool.delta[3] == pytest.approx(1 - (0.2 + (20 / 30 - 0.5)))
    assert pool.delta[4] == pytest.approx(1 - 0.2)


def test_priority_queue_works_gating_tasks_first():
    inst = synthetic(4, 15, scarcity=0.3)
    cfg = build_config(priority_queue=True)
    gate = {inst.task_ids[3]}
    res = run_cases(inst, np.full(inst.n, M0), cfg, 200, seed=10, gating=gate)
    hist = res["pool"].delay_hist
    mean = lambda i: (np.arange(hist.shape[1]) * hist[i]).sum() / hist[i].sum()   # noqa: E731
    assert mean(3) < min(mean(i) for i in range(3))
