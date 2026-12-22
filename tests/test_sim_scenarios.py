"""Scenario calendars and scenario v in the case layer (ADR 0021, decision 13;
the simulator specification in online supplement S4). Synthetic instances only. Every check is exact except the escalation
share of a stale AI, which is checked against a wide fixed band (stated in the test)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim_helpers import ARM, POS, catalogue_instance, plan, with_regime  # noqa: E402  (puts src on the path)
from allocation import M0, M1, M2B, M3  # noqa: E402
from simulation.cases import CaseLayer  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.factors import fixed_rates  # noqa: E402
from simulation.run import simulate  # noqa: E402
from simulation.scenarios import Calendar, EpisodeDay, Scenario  # noqa: E402

SHORT = {"warmup_months": 2, "measured_months": 6, "shock_month": 2}      # the event starts in month 4


def test_calendar_baseline_is_flat():
    inst = catalogue_instance(0)
    cal = Calendar(inst, build_config(), Scenario(), seed=1)
    # S03 = 24 since the MSER-5 check of Stage 8 (ADR 0021)
    assert cal.months == 72 and cal.days == 1440 and cal.weeks == 288 and cal.start == 48
    assert (cal.demand_mult == 1).all() and (cal.cap_mult == 1).all() and not any(cal.drift)
    assert (cal.episode_offset < 0).all() and cal.episode(500) is None
    assert cal.measured.sum() == 48 and not cal.measured[:24].any() and cal.measured[24]


def test_calendar_demand_shock_shortage_and_drift():
    inst = catalogue_instance(0)
    cfg = build_config(values=SHORT)
    shock = Calendar(inst, cfg, Scenario("demand_shock"))
    weeks = np.flatnonzero(shock.demand_mult != 1)
    assert weeks.tolist() == list(range(16, 16 + 4 * int(cfg["shock_months"])))
    assert shock.demand_mult[16] == pytest.approx(1 + cfg["demand_shock"])
    cut = Calendar(inst, cfg, Scenario("shortage"))
    days = np.flatnonzero(cut.cap_mult != 1)
    assert days.tolist() == list(range(80, 80 + 20 * int(cfg["shock_months"])))
    assert cut.cap_mult[80] == pytest.approx(1 - cfg["reviewer_shortage"])
    drift = Calendar(inst, cfg, Scenario("ai_drift"))
    months = [m for m, d in enumerate(drift.drift) if d]
    assert months == list(range(4, 4 + int(cfg["drift_months"])))
    assert drift.drift[4] == {ARM: cfg["drift_shift"]}


def test_calendar_regime_episode_and_stale_lags():
    inst = catalogue_instance(0, regime=True)
    reg = inst.regime
    assert reg is not None
    cfg = build_config(values=SHORT)
    cal = Calendar(inst, cfg, Scenario("regime"))
    J = reg.months
    on = np.flatnonzero(cal.episode_offset >= 0)
    assert on.tolist() == list(range(80, 80 + 20 * J))
    assert cal.episode_month.tolist() == [m in range(4, 4 + J) for m in range(8)]
    assert J == 2 and cal.episode(80 + 20 * J) is None
    for day in (80, 89, 90, 99, 100, 109, 110, 119):
        ep = cal.episode(day)
        assert ep is not None
        off = day - 80
        assert ep.stale_rules == (off < reg.tau_rules * 20)
        assert ep.stale_ai == (off < reg.tau_AI * 20)
        assert ep.stale_people == (off < reg.tau_0 * 20)
        assert np.array_equal(ep.ai, reg.step_stale if ep.stale_ai else reg.step_upd)
        assert ep.flat == ep.stale_ai
        assert np.allclose(ep.stakes, np.where(reg.exposed, 1 + reg.eta, 1.0))
    assert cal.episode(79) is None and cal.stakes(79).tolist() == [1.0] * inst.n
    pair = Calendar(inst, cfg, Scenario("regime", surge=False)).episode(80)
    assert pair is not None and pair.gamma == 0.0
    with pytest.raises(ValueError):
        Calendar(catalogue_instance(0), cfg, Scenario("regime"))


def test_random_regime_is_deterministic_without_overlap():
    inst = catalogue_instance(0, regime=True)
    reg = inst.regime
    assert reg is not None
    inst = replace(inst, regime=replace(reg, nu=0.3 * reg.chi))        # p = 0.3
    cfg = build_config(random_regime=True)
    a, b = (Calendar(inst, cfg, Scenario("regime"), seed=4) for _ in range(2))
    assert a.episode_starts == b.episode_starts and len(a.episode_starts) > 3
    assert np.all(np.diff(a.episode_starts) >= reg.months)
    assert Calendar(inst, cfg, Scenario("regime"), seed=5).episode_starts != a.episode_starts
    always = replace(inst, regime=replace(reg, nu=reg.chi))           # p = 1: back-to-back episodes
    back = Calendar(always, cfg, Scenario("regime"), seed=4)
    assert back.episode_starts == list(range(0, back.months, reg.months))


# ---- scenario v in the case layer ------------------------------------------------------------------
def regime_run(mode, months=8, **regime_kw):
    inst = with_regime(catalogue_instance(3, scarcity=5.0, quiet=True), chi=1.0, **regime_kw)
    cfg = build_config(values={**SHORT, "e4_document_error": 0.0})
    return inst, simulate(inst, plan(inst, mode), cfg, Scenario("regime"), seed=2, months=months)


def test_stale_people_err_on_every_affected_case():
    inst, res = regime_run(M0, tau_rules=0.0, tau_AI=0.0, tau_0=2.0)
    j = POS["E3-10"]
    st = res.stats
    ep = res.episode_month
    assert ep.tolist() == [False] * 4 + [True, True, False, False]
    assert np.array_equal(st["err_done"][ep, j], st["pool_cases"][ep, j])     # people stale: every case wrong
    assert st["err_done"][ep, j].sum() > 0 and not st["err_done"][~ep, j].any()


def test_stale_rules_err_on_every_covered_case_and_surge():
    inst, res = regime_run(M1, tau_rules=2.0, tau_AI=0.0, tau_0=0.0)
    j = POS["E3-10"]
    st, ep = res.stats, res.episode_month
    assert np.array_equal(st["err_now"][ep, j], st["covered"][ep, j]) and st["covered"][ep, j].sum() > 0
    per_case = st["pool_hours"][:, j] / np.maximum(st["pool_cases"][:, j], 1)
    reg = inst.regime
    assert reg is not None
    assert np.allclose(per_case[ep], inst.h0[j] * (1 + reg.gamma))
    assert np.allclose(per_case[~ep & (st["pool_cases"][:, j] > 0)], inst.h0[j])
    cfg = build_config(values={**SHORT, "e4_document_error": 0.0})
    flat = simulate(inst, plan(inst, M1), cfg, Scenario("regime", surge=False), seed=2, months=8)
    pc = flat.stats["pool_hours"][:, j] / np.maximum(flat.stats["pool_cases"][:, j], 1)
    assert np.allclose(pc[ep], inst.h0[j])                                    # H4's pair: no surge


def test_stale_ai_escalations_carry_the_surge():
    """The stale-AI branch of the exception surge (hm2 in CaseLayer.arrive), which no earlier test pinned (ADR 0023; written before the realised review quality was read): an escalated case of an exposed
    task takes h0 (1 + gamma) pool hours while the AI is stale, h0 outside the episode, and h0 without the surge."""
    inst, res = regime_run(M2B, tau_rules=0.0, tau_AI=2.0, tau_0=0.0)
    j = POS["E3-10"]
    st, ep = res.stats, res.episode_month
    reg = inst.regime
    assert reg is not None and reg.gamma > 0
    busy = st["pool_cases"][:, j] > 0
    assert (ep & busy).any() and (~ep & busy).any()
    per_case = st["pool_hours"][:, j] / np.maximum(st["pool_cases"][:, j], 1)
    assert np.allclose(per_case[ep & busy], inst.h0[j] * (1 + reg.gamma))
    assert np.allclose(per_case[~ep & busy], inst.h0[j])
    cfg = build_config(values={**SHORT, "e4_document_error": 0.0})
    flat = simulate(inst, plan(inst, M2B), cfg, Scenario("regime", surge=False), seed=2, months=8)
    busy_f = flat.stats["pool_cases"][:, j] > 0
    pc = flat.stats["pool_hours"][:, j] / np.maximum(flat.stats["pool_cases"][:, j], 1)
    assert (ep & busy_f).any() and np.allclose(pc[busy_f], inst.h0[j])          # H4's pair: no surge


def test_stale_reviewer_catches_nothing():
    inst, res = regime_run(M3, tau_rules=0.0, tau_AI=2.0, tau_0=2.0)
    j = POS["E3-10"]
    st, ep = res.stats, res.episode_month
    assert st["m3_wrong"][ep, j].sum() > 0 and not st["m3_caught"][ep, j].any()


def test_stale_ai_is_escalated_at_f():
    """Fixed before the run: with every affected output wrong, the escalation share must lie within
    f +- 0.05 for a stale AI (no discrimination) and above 0.6 with the ROC (A = 0.95); about 2,000 cases,
    binomial SE below 0.01."""
    inst = catalogue_instance(4, quiet=True)
    n = inst.n
    inst = replace(inst, A=np.full(n, 0.95))
    cfg = build_config()
    modes = plan(inst, M2B)
    rates = fixed_rates(inst)
    exposed = np.ones(n, dtype=bool)

    def share(flat):
        layer = CaseLayer(inst, modes, cfg, seed=7)
        ep = EpisodeDay(exposed=exposed, chi=1.0, stale_rules=False, stale_ai=True, stale_people=False, gamma=0.0,
                        ai=np.ones(n), agent=np.ones(n), flat=flat, stakes=np.ones(n))
        for d in range(6):
            layer.arrive(d, 1.0, rates, ep)
        return layer.stats["escalated"].sum() / layer.stats["arrivals"].sum(), layer.stats["arrivals"].sum()

    s_flat, k = share(True)
    s_roc, _ = share(False)
    assert k > 2000
    assert abs(s_flat - inst.f_b) < 0.05 and s_roc > 0.6


def test_stakes_raise_the_direct_cost_of_exposed_tasks():
    inst = with_regime(catalogue_instance(3, scarcity=5.0, quiet=True), chi=0.0)
    inst = replace(inst, P=np.zeros_like(inst.P))
    reg = inst.regime
    assert reg is not None
    cfg = build_config(values={**SHORT, "e4_document_error": 0.0})
    j = POS["E3-10"]
    res = simulate(inst, plan(inst, M0), cfg, Scenario("regime"), seed=2, months=6,
                   inject={30: [("E3-10", 0, 1)], 85: [("E3-10", 0, 1)]})
    cost = res.chains["all"].event_cost_task[:, j]
    assert cost[1] == pytest.approx(inst.L[j]) and cost[4] == pytest.approx(inst.L[j] * (1 + reg.eta))


def test_drift_raises_errors_only_in_the_drift_months():
    inst = catalogue_instance(5, scarcity=5.0)
    cfg = build_config(values={**SHORT, "drift_shift": 3.0, "drift_months": 1})
    base = simulate(inst, plan(inst, M3), cfg, Scenario(), seed=3, months=6)
    drift = simulate(inst, plan(inst, M3), cfg, Scenario("ai_drift"), seed=3, months=6)
    wrong_b, wrong_d = base.stats["ai_wrong"].sum(axis=1), drift.stats["ai_wrong"].sum(axis=1)
    assert np.array_equal(wrong_b[:4], wrong_d[:4]) and np.array_equal(wrong_b[5:], wrong_d[5:])
    assert wrong_d[4] > 1.5 * wrong_b[4]


def test_demand_shock_and_shortage_reach_the_run():
    inst = catalogue_instance(5)
    cfg = build_config(values=SHORT)
    base = simulate(inst, plan(inst, M0), cfg, Scenario(), seed=3, months=6)
    shock = simulate(inst, plan(inst, M0), cfg, Scenario("demand_shock"), seed=3, months=6)
    assert np.array_equal(base.demand[:16], shock.demand[:16])
    assert np.allclose(shock.demand[16:20] - base.demand[16:20], cfg["demand_shock"] * cfg["mu_week"])
    cut = simulate(inst, plan(inst, M0), cfg, Scenario("shortage"), seed=3, months=6)
    cap_b, cap_c = base.pools[0]["capacity"], cut.pools[0]["capacity"]
    assert np.allclose(cap_c[80:100], cap_b[80:100] * (1 - cfg["reviewer_shortage"]))
    assert np.array_equal(cap_c[:80], cap_b[:80])
