"""The pre-specified quantities computed outside the frozen code (scripts/supplementary.py; ADR 0023, decision 7):
each table is written with its manifest, the MILP-evaluated J is matched to its own plan, the normal and episode
means and the surge difference equal a direct computation from the stored arrays, the realised dilution of H2 is
paired by point, the result is deterministic, and a calibrated store is refused without --unblind. Synthetic
stand-in instances and short horizons only."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from exp_helpers import synthetic_builder  # noqa: F401  (puts src on the path)
from experiments import design, reporting, runner  # noqa: E402
from experiments.design import BASELINE  # noqa: E402
from experiments.store import Store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import supplementary as sup  # noqa: E402

QUICK = (("warmup_months", 1), ("measured_months", 2))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("sup")
    opts = runner.Options(R=3, workers=0, out=root, synthetic=True, sim_values=QUICK, plan_q=40, eval_q=200,
                          check_every=20, log_every=1e9)
    a = replace(design.layer_a(arms=("opus",))[0], policies=("P6", "P8"),
                scenarios=BASELINE + (("regime", True), ("regime", False)))
    c = replace(design.layer_c(arms=("opus",))[0], policies=("P6", "P8"))
    runner.run([a, c], opts, log=lambda *_: None)
    st = Store(root)
    groups = []
    for r in st.rows("A"):
        for basis in ("base", "L"):
            groups.append(dict(layer="A", label=r["label"], arm=r["arm"], scenario=r["scenario"], policy=r["policy"],
                               basis=basis, R=r["R"], invalid=0, estimate=1000.0 + len(groups), lo=0, hi=0))
    reporting.write_csv(root / "analysis" / "groups.csv", groups)
    reporting.write_manifest(root / "analysis")
    return root


def test_tables_and_manifest(store, tmp_path):
    res = sup.run(store, tmp_path / "x", B=200, log=lambda *_: None)
    assert set(res) == {"extra_milp", "extra_rq", "extra_ops", "extra_h2"}
    assert all(res[k] for k in res)
    assert {r["table"] for r in reporting.read(tmp_path / "x" / "manifest.csv")} == set(res)


def test_milp_j_matches_its_plan(store, tmp_path):
    res = sup.run(store, tmp_path / "x", B=200, log=lambda *_: None)
    plans = sup.plan_map(Path(store))
    groups = {(g["scenario"], g["policy"], g["basis"]): float(g["estimate"])
              for g in reporting.read(Path(store) / "analysis" / "groups.csv")}
    for r in res["extra_milp"]:
        assert r["J_milp"] == pytest.approx(plans[r["plan_hash"]]["objective"])
        assert r["J_sim"] == groups[(r["scenario"], r["policy"], r["basis"])]
        assert r["rel_gap"] == pytest.approx((r["J_milp"] - r["J_sim"]) / r["J_sim"])


def test_review_quality_and_surge_difference_equal_a_direct_computation(store, tmp_path):
    res = sup.run(store, tmp_path / "x", B=200, log=lambda *_: None)
    st = Store(store)
    arrays = {(r["policy"], r["scenario"]): st.load_group(Path(store) / r["file"]) for r in st.rows("A")}
    for r in res["extra_rq"]:
        j = sup.RQ.index(r["measure"])
        if r["scenario"] == "regime minus regime-nosurge":
            d = arrays[(r["policy"], "regime")]["rq_episode"][:, j] - arrays[(r["policy"], "regime-nosurge")]["rq_episode"][:, j]
        else:
            d = arrays[(r["policy"], r["scenario"])]["rq_" + r["period"]][:, j]
        d = d[np.isfinite(d)]
        if d.size:
            assert r["estimate"] == pytest.approx(d.mean())
            assert r["n"] == d.size
    assert any(r["scenario"] == "regime minus regime-nosurge" for r in res["extra_rq"])


def test_h2_dilution_is_paired_by_point(store, tmp_path):
    res = sup.run(store, tmp_path / "x", B=200, log=lambda *_: None)
    st = Store(store)
    d = {r["policy"]: st.load_group(Path(store) / r["file"])["rq_normal"][:, 0] for r in st.rows("C")}
    diff = [r for r in res["extra_h2"] if r["measure"] == "delta_P8_minus_P6"]
    assert len(diff) == 1 and diff[0]["estimate"] == pytest.approx(np.nanmean(d["P8"] - d["P6"]))


def test_deterministic(store, tmp_path):
    sup.run(store, tmp_path / "a", B=200, log=lambda *_: None)
    sup.run(store, tmp_path / "b", B=200, log=lambda *_: None)
    ma, mb = (reporting.read(tmp_path / s / "manifest.csv") for s in ("a", "b"))
    assert [r["sha256"] for r in ma] == [r["sha256"] for r in mb]


@pytest.fixture(scope="module")
def oat_store(tmp_path_factory):
    """Two OAT cells of one arm, one with the regime change, run synthetically (ADR 0023, decision 7, item 5)."""
    root = tmp_path_factory.mktemp("oat")
    opts = runner.Options(R=3, workers=0, out=root, synthetic=True, sim_values=QUICK, plan_q=40, eval_q=200,
                          check_every=20, log_every=1e9)
    cells = design.oat_cells(arms=("opus",))
    pick = [cells[0]] + [c for c in cells if len(c.scenarios) > 1][:1]
    assert len(pick) == 2
    runner.run(pick, opts, log=lambda *_: None)
    reporting.write_csv(root / "analysis" / "groups.csv", [dict(layer="A", label="x", estimate=1.0)])
    reporting.write_manifest(root / "analysis")
    return root, pick


def _csv_bytes(tmp, name, rows):
    reporting.write_csv(tmp / f"{name}.csv", rows)
    return (tmp / f"{name}.csv").read_bytes()


def test_oat_rows_are_the_frozen_compare_cell(oat_store, tmp_path):
    from experiments import analysis
    root, pick = oat_store
    res = sup.run_oat(root, tmp_path / "o", B=200, arms=("opus",), log=lambda *_: None)
    data = analysis.Data(root, ("opus",), None, 200, None)
    ref = {"groups": [], "paired": [], "criteria": []}
    for cell in pick:
        for scen in analysis.scenarios_of(cell):
            analysis.compare_cell(data, "oat", cell, scen, ref)
    for name, key in (("extra_oat_paired", "paired"), ("extra_oat_criteria", "criteria")):
        assert res[name], name
        assert _csv_bytes(tmp_path / "a", name, res[name]) == _csv_bytes(tmp_path / "b", name, ref[key])
    got = {(r["label"], r["scenario"], r["basis"], r["comparison"]) for r in res["extra_oat_paired"]}
    for cell in pick:
        for scen in analysis.scenarios_of(cell):
            for basis in ("base", "L"):
                assert {(cell.label, scen, basis, "G"), (cell.label, scen, basis, "P8-vs-P6")} <= got
    assert {r["layer"] for r in res["extra_oat_paired"]} == {"oat"}
    assert {r["comparison"] for r in res["extra_oat_criteria"]} == {"P8-vs-P6"}
    assert {r["table"] for r in reporting.read(tmp_path / "o" / "manifest.csv")} == set(sup.OAT_TABLES)


def test_oat_is_deterministic_and_leaves_the_other_tables(oat_store, tmp_path):
    root, _ = oat_store
    sup.run_oat(root, tmp_path / "a", B=200, arms=("opus",), log=lambda *_: None)
    sup.run_oat(root, tmp_path / "b", B=200, arms=("opus",), log=lambda *_: None)
    ma, mb = (reporting.read(tmp_path / s / "manifest.csv") for s in ("a", "b"))
    assert [r["sha256"] for r in ma] == [r["sha256"] for r in mb]
    assert not (Path(root) / "analysis-extra").exists()          # --oat writes only its own folder


def test_a_calibrated_store_needs_unblind(tmp_path):
    (tmp_path / "run-options.json").write_text(json.dumps({"synthetic": False}), encoding="utf-8")
    assert sup.calibrated(tmp_path)
    (tmp_path / "run-options.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    assert not sup.calibrated(tmp_path)
