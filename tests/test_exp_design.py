"""The cells of the Stage 9 design (ADR 0022; src/experiments/design.py and oat.py). Counts against the
decisions; every cell builds on the synthetic stand-in; the OAT mapping is checked against the input tables.
Nothing is planned or simulated here."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from exp_helpers import synthetic_builder  # noqa: E402  (puts src on the path)
from allocation.policies import POLICY_NAMES  # noqa: E402
from experiments import design, oat  # noqa: E402
from experiments.design import (A_GRID, LLM_ARMS, NU_GRID, POOL_LEVELS, SEED0, count_groups, seeds)  # noqa: E402


def test_layer_a_b_counts():
    a = design.cells("A")
    assert len(a) == 3 and count_groups(a)["groups"] == 3 * 14 * 6
    assert all(c.policies == POLICY_NAMES for c in a)
    assert ("regime", False) in a[0].scenarios and ("regime", True) in a[0].scenarios
    b = design.cells("B")
    assert len(b) == 6
    assert count_groups(b)["groups"] == 3 * 15 * 6 + 3 * 15 * 2
    assert {c.truth for c in b} == {("perturb", "independent"), ("perturb", "class")}


def test_layer_c_design_is_reproducible_and_in_range():
    u1, u2 = design.lhs(128, design.LHS_SEED), design.lhs(128, design.LHS_SEED)
    assert np.array_equal(u1, u2) and u1.shape == (128, 5)
    for col in range(5):                     # a Latin hypercube: one point per stratum in every dimension
        assert sorted(np.floor(u1[:, col] * 128).astype(int)) == list(range(128))
    pts = design.scale_points(u1)
    for (name, lo, hi) in design.LAYER_C_RANGES:
        v = np.array([p[name] for p in pts])
        assert v.min() >= lo and v.max() <= hi
    g = design.scale_points(u1, family="gamma")
    assert "var_D" in g[0] and "rho_D" not in g[0]
    assert g[5]["var_D"] / design.VAR_D_RANGE[1] == pytest.approx(pts[5]["rho_D"] / 0.806758)
    c = design.cells("C")
    assert len(c) == 3 * 128 and count_groups(c)["groups"] == 3 * 128 * 7
    assert c[0].spec == next(x for x in c if x.arm == "gemini").spec.with_(arm="opus")   # one design for all arms


def test_write_layer_c_design(tmp_path):
    paths = design.write_layer_c_design(tmp_path)
    lines = paths[0].read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# ADR 0022") and "min_distance=" in lines[0]
    assert len(lines) == 2 + 128
    assert len(paths[1].read_text(encoding="utf-8").splitlines()) == 2 + 8


def test_grids_robustness_counts():
    g = design.cells("grids")
    assert len(g) == 5 * 25 * 3
    g5 = [c for c in g if c.label.startswith("GRID-5")]
    assert all(c.scenarios == design.REGIME and c.policies == design.GRID5_POLICIES for c in g5)
    r = design.robustness(n=8)
    assert {c.layer for c in r} == {"robust-v1-A", "robust-v1-C", "robust-gamma-A", "robust-gamma-C"}
    assert all(c.spec.reviewer == "global" for c in r if "v1" in c.layer)
    assert all(c.spec.family == "gamma" for c in r if "gamma" in c.layer)
    assert all("var_D" in dict(c.spec.values) for c in r if c.layer == "robust-gamma-C")


def test_sensitivity_cases():
    s = design.cells("sensitivity")
    per_arm = [c for c in s if c.arm == "opus"]
    assert len(per_arm) == 11 + 3 + len(NU_GRID)       # 11 in both scenarios; 9, 11a, 11b and the nu grid regime-only
    both = [c for c in per_arm if len(c.scenarios) == 2]
    assert len(both) == 11
    labels = {c.label.split(":")[0].split("-")[0] for c in per_arm}
    assert labels == {f"{i:02d}" for i in range(1, 14)} - {"11"} | {"11a", "11b", "11c"}
    human = next(c for c in per_arm if c.label.startswith("07"))
    assert dict(human.plan_kw) == {"human_D": True} and dict(human.sim.switches) == {"human_D": True}
    assert dict(next(c for c in per_arm if c.label.startswith("13")).sim.switches) == {"manual_load": True}
    assert all(c.policies == design.CORE for c in s)


def test_oat_routing_and_counts():
    o = design.cells("oat")
    stage6 = [c for c in o if c.label.startswith("OAT-")]
    srows = [c for c in o if c.label.startswith("S")]
    rows = oat.rows()
    glob = [s for s, r in rows.items() if not r["arm_1"] and s not in oat.ALIASES]
    per_arm = [s for s, r in rows.items() if r["arm_1"] and "jev" not in r["arm_1"]]
    jev = [s for s, r in rows.items() if "jev" in r["arm_1"]]
    assert (len(glob), len(per_arm), len(jev)) == (76, 113, 16)
    assert len(stage6) == 2 * (3 * 76 + 113 + 3 * 16)
    assert len(srows) == 3 * (2 * 30 + 2)
    byid = lambda s: [c for c in stage6 if c.label.startswith(s + ":")]   # noqa: E731
    assert all(c.spec.family == "gamma" for s in oat.GAMMA_ONLY for c in byid(s))
    assert all(c.spec.family == "probit" for s in oat.PROBIT_ONLY for c in byid(s))
    assert all(len(c.scenarios) == 2 for s in oat.REGIME_ROWS if s not in oat.ALIASES for c in byid(s))
    assert all(c.spec.jev for s in jev for c in byid(s))
    r0 = [s for s, r in rows.items() if r["param_1"] in oat.GLOBAL_REVIEWER]
    assert all(c.spec.reviewer == "global" for s in r0 for c in byid(s))
    s34 = [c for c in srows if c.label.startswith("S34:")]
    assert all({n for n, _ in c.scenarios} == {"demand_shock", "shortage"} for c in s34)
    assert not any(c.label.startswith("S20:low") or c.label.startswith("S40:low") for c in srows)


def test_oat_mapping_matches_the_tables():
    """Every task-scoped row moves at least one task, and each moved task's base is the row's base."""
    for sid in oat.rows():
        if oat.kind(sid) != "task":
            continue
        moved = oat.moved_tasks(sid)
        assert moved, sid
        b = oat.levels_of(sid)["base"]
        assert all(abs(tb - b) <= 1e-9 * max(1.0, abs(b)) for tb, _, _ in moved.values()), sid
    with open(oat.PARAMS, encoding="utf-8") as f:
        cw = next(r for r in csv.DictReader(f) if r["param"] == "chi_window")
    rv = oat.levels_of("OAT-176")
    # the table prints six significant digits, so the alias holds to that precision
    assert [float(cw[k]) / 36 for k in ("low", "base", "high")] == pytest.approx([rv["low"], rv["base"], rv["high"]],
                                                                                    rel=1e-5)


def test_oat_apply_moves_only_its_tasks():
    inst = synthetic_builder("opus")
    sid = next(s for s, r in oat.rows().items() if r["param_1"] == "L_i")
    lo = oat.apply(inst, sid, "low", absolute=False)
    moved = {inst.task_ids.index(t) for t in oat.moved_tasks(sid)}
    diff = set(np.flatnonzero(lo.L != inst.L))
    assert diff == moved
    k_row = next(s for s, r in oat.rows().items() if r["param_1"] == "k")
    hi = oat.apply(inst, k_row, "high", absolute=False)
    dt = oat.rows()[k_row]["scope_1"]
    idx = [i for i, d in enumerate(inst.decision_type) if d == dt]
    assert (hi.eH[idx] > inst.eH[idx]).all() and (hi.h0[idx] > inst.h0[idx]).all()
    with pytest.raises(ValueError):
        oat.apply(inst, next(s for s in oat.rows() if oat.kind(s) == "global"), "low")


def test_plan_level_cells():
    st = design.cells("stability")
    assert len(st) == 3 * 6 and all(c.plan_level for c in st)
    assert {(c.plan_q, c.plan_seed) for c in st} == {(2000, 1)} | {(1000, s) for s in range(1, 6)}
    mm = design.cells("modemap")
    assert len(mm) == 3 * len(POOL_LEVELS) * 2 * len(A_GRID)
    pv = design.cells("pvmap")
    assert len(pv) == 3 * 2 * len(NU_GRID) * len(A_GRID)


def test_pilot_and_added():
    p = design.cells("pilot")
    assert {c.layer for c in p} == {"pilot-A", "pilot-B", "pilot-C"}
    assert len([c for c in p if c.layer == "pilot-C"]) == 3 * 8
    assert all(c.scenarios == design.BASELINE + design.REGIME for c in p if c.layer == "pilot-B")
    ad = design.cells("added")
    assert len(ad) == 9
    sf = next(c for c in ad if c.label.startswith("single-firm"))
    assert sf.extra[0] == "single_firm" and len(sf.extra[1]) == 18


def test_cells_are_deterministic_and_keys_unique():
    for layer in ("A", "B", "sensitivity", "added", "stability"):
        a, b = design.cells(layer), design.cells(layer)
        assert [c.key() for c in a] == [c.key() for c in b]
        assert len({c.key() for c in a}) == len(a), layer


def test_every_cell_builds_on_the_stand_in():
    for layer in ("A", "sensitivity", "added", "stability", "grids"):
        for c in design.cells(layer, arms=("opus",)):
            inst = design.build(c.spec, builder=synthetic_builder)
            assert inst.n in (35, 18)
    for c in design.cells("oat", arms=("opus",))[:60]:
        design.build(c.spec, builder=synthetic_builder)
    for c in design.cells("modemap", arms=("opus",))[:6] + design.cells("pvmap", arms=("opus",))[:6]:
        design.build(c.spec, builder=synthetic_builder)


def test_seeds_disjoint_from_stage8():
    s = seeds(300)
    assert s[0] == SEED0 == 100001 and s[-1] == 100300
    stage8 = {b + r for b in (7001, 8001, 10001, 13001, 20001, 20101, 20201, 20301, 20401, 30001) for r in range(30)}
    assert not stage8 & set(s)
