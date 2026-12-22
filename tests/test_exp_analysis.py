"""The Stage 9 analysis (ADR 0022, decisions 1-10; src/experiments/analysis.py) on constructed data with known
answers, and end to end on a tiny synthetic store."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from allocation_helpers import synthetic  # noqa: E402  (puts src on the path)
from exp_helpers import synthetic_builder  # noqa: E402
from allocation import M0, M1, M2A, M3, M4  # noqa: E402
from allocation.core import delta, reviewer_r_o, roc_catch  # noqa: E402
from experiments import analysis, design, runner, stats  # noqa: E402
from experiments.design import BASELINE, REGIME  # noqa: E402

B = 400


# ---- the exposure of H3 -------------------------------------------------------------------------------------
def test_exposure_hand_case():
    inst = synthetic(4, 3)
    modes = np.array([M0, M2A, M3, M4])
    load = 0.6
    d = float(delta(load, inst.rv))
    r, _ = reviewer_r_o(inst.eH, d, inst.rv)
    t_a = roc_catch(inst.A, inst.f_a)
    w = inst.V * inst.Lt
    b = [0.0, inst.eAI[1] * (1 - t_a[1]), inst.eAI[2] * (1 - r[2]), inst.pi[3] * inst.eA[3]]
    want_B = float(np.sum(w * np.array(b)))
    B_, S = analysis.exposure(inst, modes, load)
    assert B_ == pytest.approx(want_B, rel=1e-12)
    assert S == pytest.approx(want_B / float(np.sum(w * inst.eAI)), rel=1e-12)
    assert analysis.exposure(inst, np.full(4, M1), load)[0] == 0.0


def test_autonomy_and_review_load():
    inst = synthetic(4, 3)
    modes = np.array([M0, M1, M3, M4])
    w = inst.V * inst.Lt
    assert analysis.autonomy_share(inst, modes) == pytest.approx((w[1] + w[3]) / w.sum())
    assert analysis.review_load(inst, modes) == pytest.approx(inst.V[2] * inst.hR[2] / inst.H)


# ---- H1, H2, H3, H5 on constructed point tables -----------------------------------------------------------------
def points(n=64, seed=1, effect=True):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cv, mbar, rho, beta0, s = rng.uniform(0, 2), rng.uniform(1, 3), rng.uniform(0, 0.8), rng.uniform(0, 0.6), \
            rng.uniform(0.25, 0.9)
        aut, util = rng.uniform(0.2, 0.8), rng.uniform(0.3, 1.0)
        G = (0.05 * cv + 0.04 * mbar if effect else 0.0) + rng.normal(0, 0.01)
        gap = (2 + 3 / s if effect else 0) + rng.normal(0, 0.3)
        rows.append(dict(cv=cv, mbar=mbar, rho=rho, beta0=beta0, s_pool=s, P_scale=rng.uniform(0.5, 1.75),
                         autonomy6=aut, util6=util, G_base=G, G_L=G, nM3_6=10 + gap, nM3_8=10.0,
                         load6=0.5 + 0.05 * gap, load8=0.5, planned6=0.5 + 0.1 / s,
                         S8=0.3 - (0.1 * rho if effect else 0) + rng.normal(0, 0.005),
                         S8c=0.3 + rng.normal(0, 0.005)))
    return rows


def test_h1_h2_h3_detect_constructed_effects_and_not_null():
    yes, no = points(effect=True), points(effect=False, seed=2)
    assert all(p["p"] < 0.01 for p in analysis.test_h1(yes, "base", B))
    assert any(p["p"] > 0.05 for p in analysis.test_h1(no, "base", B))
    parts, extra = analysis.test_h2(yes, B)
    assert len(parts) == 4 and all(p["p"] < 0.01 for p in parts) and "reported" in extra["part"]
    assert all(p["p"] < 0.01 for p in analysis.test_h3(yes, B))
    assert analysis.test_h3(no, B)[1]["p"] > 0.01


def test_h5_detects_an_interaction():
    rows = points(n=96, seed=3)
    comp = (stats.zscore([r["mbar"] for r in rows]) + stats.zscore([r["rho"] for r in rows])) / 2
    coup = (stats.zscore([r["autonomy6"] for r in rows]) + stats.zscore([r["util6"] for r in rows])) / 2
    zc, zu = stats.zscore(comp), stats.zscore(coup)
    rng = np.random.default_rng(9)
    for r, a, b in zip(rows, zc, zu):
        r["G_base"] = 0.02 * a * b + rng.normal(0, 0.005)
    assert analysis.test_h5(rows, "base", B)[0]["p"] < 0.01
    for r in rows:
        r["G_base"] = rng.normal(0, 0.005)
    assert analysis.test_h5(rows, "base", B)[0]["p"] > 0.01


# ---- H4 and the criteria on constructed groups --------------------------------------------------------------------
class Stub:
    """A stand-in for analysis.Data: constructed groups, no store."""

    def __init__(self, groups, B=B):
        self.groups, self.B = groups, B

    def group(self, layer, cell, policy, scen):
        return self.groups.get((policy, scen))


def grp(level, R=20, M=4, seed=0, **extra):
    rng = np.random.default_rng(seed)
    C = level + rng.normal(0, 0.01 * level, (R, M))
    g = dict(C_base=C, C_L=C * 1.1, Lam_base=np.zeros((R, M)), Lam_L=np.zeros((R, M)),
             seeds=np.arange(100001, 100001 + R), valid=np.ones(R, bool), fill=np.full(R, 0.95),
             omega2=np.ones((R, 3, 4)), eb_omega2=np.zeros((R, 3, 4)), hours_regular=np.full(R, 100.0),
             hours_overtime=np.zeros(R), escalated=np.ones((R, 3)))
    g.update(extra)
    return g


def h4_groups(inc):
    out = {}
    for k, (p, x) in enumerate(inc.items()):
        out[(p, "baseline")] = grp(100.0, seed=k)
        out[(p, "regime")] = grp(100.0 * (1 + x[0]), seed=k)
        out[(p, "regime-nosurge")] = grp(100.0 * (1 + x[1]), seed=k)
    return out


def test_h4_supported_and_not():
    cell = replace(design.layer_a(arms=("opus",))[0], policies=("P2", "P5-r", "P6", "P8"))
    inc = {"P2": (0.5, 0.3), "P5-r": (0.4, 0.2), "P6": (0.1, 0.1), "P8": (0.05, 0.05)}
    out = {"h4": []}
    parts = analysis.h4_test(Stub(h4_groups(inc)), "A", cell, "base", out)
    assert stats.iut([p["p"] for p in parts]) < 0.01
    ranks = {r["policy"]: r["rank"] for r in out["h4"]}
    assert ranks["P2"] == 1 and ranks["P5-r"] == 2
    inc["P5-r"] = (0.05, 0.02)                    # P5-r no longer above P6
    parts = analysis.h4_test(Stub(h4_groups(inc)), "A", cell, "base", {"h4": []})
    assert stats.iut([p["p"] for p in parts]) > 0.5


def test_compare_cell_signs_and_classes():
    cell = replace(design.layer_a(arms=("opus",))[0], policies=("P6", "P8"), scenarios=BASELINE)
    g = {("P6", "baseline"): grp(100.0, seed=1, fill=np.full(20, 0.90)),
         ("P8", "baseline"): grp(90.0, seed=2, fill=np.full(20, 0.97))}
    out = {k: [] for k in ("groups", "paired", "criteria")}
    analysis.compare_cell(Stub(g), "A", cell, "baseline", out)
    pair = {(r["comparison"], r["basis"]): r for r in out["paired"]}
    assert pair[("P8-vs-P6", "base")]["estimate"] == pytest.approx(-0.1, abs=0.01)
    assert pair[("P8-vs-P6", "base")]["cls"] == "better"
    assert pair[("G", "base")]["estimate"] == pytest.approx(0.1, abs=0.01)
    crit = {(r["criterion"], r["basis"]): r for r in out["criteria"]}
    assert crit[("fill", "-")]["cls"] == "better" and crit[("fill", "-")]["estimate"] > 0
    assert crit[("mean_cost", "base")]["cls"] == "better"
    assert crit[("pool_hours", "-")]["cls"] == "equivalent"


# ---- RQ2, nu*, verdicts -------------------------------------------------------------------------------------------
def test_rq2_shares_and_exclusion():
    rows = []
    for i, (j6, j8, lo) in enumerate([(100, 90, 0.05), (100, 80, 0.1), (100, 99.9, -0.02)]):
        r = dict(arm="opus", infeasible=False, G_base_lo=lo, G_base_hi=lo + 0.1, G_L_lo=lo, G_L_hi=lo + 0.1,
                 J_P6_base=j6, J_P8_base=j8, J_P6_L=j6, J_P8_L=j8)
        for abl in analysis.ABLATIONS:
            r[f"J_{abl}_base"] = r[f"J_{abl}_L"] = j8 + 0.5 * (j6 - j8)
        rows.append(r)
    out = {"_points": {"main": rows}, "rq2": []}
    analysis.rq2(out)
    r = next(x for x in out["rq2"] if x["ablation"] == "P7-d" and x["basis"] == "base")
    assert r["points"] == 2 and r["excluded"] == 1 and r["pooled_share"] == pytest.approx(0.5)


def test_nu_star():
    assert analysis.nu_star([M1, M1, M3, M3, M3, M3]) == repr(design.NU_GRID[2])
    assert analysis.nu_star([M1] * 6) == "M1 throughout"
    assert analysis.nu_star([M3, M1, M1, M1, M1, M1]) == "not M1 at the smallest nu"


def test_verdicts():
    arms = ("opus", "gemini", "luna")
    dec = {(h, v, a, b): (True, "+") for h in analysis.HYPS for v in analysis.VARIANTS for a in arms
           for b in analysis.BASES}
    dec[("H2", "main", "luna", "L")] = (False, "+")
    dec[("H3", "gamma", "opus", "base")] = (True, "mixed")
    del dec[("H5", "v1", "opus", "base")]
    rows = {r["hypothesis"]: r for r in analysis.verdicts(dec, arms)}
    assert rows["H1"]["supported_main"] is True and rows["H1"]["robust"] is True
    assert rows["H2"]["supported_main"] is False and rows["H2"]["robust"] is False
    assert rows["H3"]["supported_gamma"] is True and rows["H3"]["robust"] is False
    assert rows["H5"]["supported_v1"] == "not run" and rows["H5"]["robust"] is False


# ---- end to end on a tiny synthetic store ---------------------------------------------------------------------------
def test_end_to_end_tables(tmp_path):
    a = replace(design.layer_a(arms=("opus",))[0], scenarios=BASELINE + REGIME + (("regime", False),))
    c = design.layer_c(arms=("opus",))[:4]
    opts = runner.Options(R=3, workers=0, out=tmp_path, synthetic=True,
                          sim_values=(("warmup_months", 1), ("measured_months", 2)), plan_q=40, eval_q=200,
                          log_every=1e9)
    runner.run([a] + c, opts, log=lambda *_: None)
    res = analysis.run(tmp_path, arms=("opus",), builder=synthetic_builder, B=200, log=lambda *_: None, plan_q=40)
    assert set(analysis.TABLES) <= set(res)
    hyp = {(r["hypothesis"], r["basis"]) for r in res["hypotheses"] if r["variant"] == "main" and r["subset"] == "all"}
    assert {("H1", "base"), ("H2", "L"), ("H3", "base"), ("H4", "base"), ("H5", "L")} <= hyp
    assert len(res["verdicts"]) == 5 and all(v["supported_v1"] == "not run" for v in res["verdicts"])
    pts = [r for r in res["points"] if not r["infeasible"]]
    assert len(pts) == 4 and all(np.isfinite(r["G_base"]) and np.isfinite(r["S8"]) for r in pts)
    assert res["paired"] and res["criteria"] and res["notwin"] and res["ranking"] and res["rq1"]
    from allocation.policies import POLICY_NAMES
    assert {r["policy"] for r in res["h4"]} == set(POLICY_NAMES)
    partial = replace(a, policies=("P2", "P8"))                 # H4 needs every policy: otherwise it says so
    out = {"h4": []}
    data = analysis.Data(tmp_path / "none", arms=("opus",), builder=synthetic_builder, B=100, plan_q=40)
    assert analysis.h4_test(data, "A", partial, "base", out)[0]["part"] == "H4 data incomplete"
