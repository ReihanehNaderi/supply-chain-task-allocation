"""The Stage 9 runner (ADR 0022, decisions 2, 11-13; src/experiments/runner.py, plans.py, store.py, summary.py):
end to end, resuming, independence from the worker count, the failure classes, the oracle, the single-firm
pools and plan-level cells. Synthetic stand-in instances and short horizons only."""

from __future__ import annotations

import csv
from dataclasses import replace

import numpy as np
import pytest

from exp_helpers import synthetic_builder  # noqa: E402  (puts src on the path)
from experiments import design, runner  # noqa: E402
from experiments.design import BASELINE, REGIME, InstanceSpec  # noqa: E402
from experiments.store import Store, sha256  # noqa: E402

QUICK = (("warmup_months", 1), ("measured_months", 2))


def opts(tmp, workers=0, R=2):
    return runner.Options(R=R, workers=workers, out=tmp, synthetic=True, sim_values=QUICK, plan_q=40, eval_q=200,
                          check_every=20, log_every=1e9)


def small_a():
    c = design.layer_a(arms=("opus",))[0]
    return [replace(c, layer="T", policies=("P2", "P8"), scenarios=BASELINE + (("regime", False),))]


def arrays(store: Store, layer: str) -> dict:
    out = {}
    for r in store.rows(layer):
        if r["status"] == "done":
            out[(r["cell"], r["policy"], r["scenario"])] = store.load_group(store.root / r["file"])
    return out


def same_arrays(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].keys() == b[k].keys()
        for name in a[k]:
            assert np.array_equal(a[k][name], b[k][name], equal_nan=True), (k, name)


def test_end_to_end_and_store(tmp_path):
    out = runner.run(small_a(), opts(tmp_path), log=lambda *_: None)
    assert out["replications"] == 2 * 2 * 2
    st = Store(tmp_path)
    rows = st.rows("T")
    assert len(rows) == 4 and all(r["status"] == "done" for r in rows)
    assert {r["scenario"] for r in rows} == {"baseline", "regime-nosurge"}
    for r in rows:
        f = tmp_path / r["file"]
        assert sha256(f) == r["sha256"] and r["seed_first"] == "100001" and r["R"] == "2"
        z = st.load_group(f)
        assert z["C_base"].shape == (2, 2) and z["Lam_L"].shape == (2, 2)
        assert list(z["seeds"]) == [100001, 100002] and z["valid"].all()
        assert r["plan_hash"] and r["commit"] is not None and r["highs"]
    man = list(csv.DictReader(open(tmp_path / "manifest.csv", encoding="utf-8")))
    assert {m["file"] for m in man} == {r["file"] for r in rows}
    plans = list((tmp_path / "raw" / "plans").glob("*.json"))
    assert len(plans) == 1


def test_resume_skips_done_groups_and_recomputes_identically(tmp_path):
    runner.run(small_a(), opts(tmp_path), log=lambda *_: None)
    st = Store(tmp_path)
    before = arrays(st, "T")
    again = runner.run(small_a(), opts(tmp_path), log=lambda *_: None)
    assert again["replications"] == 0 and again["plan_jobs"] == 0
    gone = st.rows("T")[0]
    (tmp_path / gone["file"]).unlink()                      # an interrupted group: its file is missing
    third = runner.run(small_a(), opts(tmp_path), log=lambda *_: None)
    assert third["replications"] == 2
    same_arrays(before, arrays(Store(tmp_path), "T"))


def test_results_do_not_depend_on_the_worker_count(tmp_path):
    a, b = tmp_path / "w0", tmp_path / "w2"
    runner.run(small_a(), opts(a, workers=0), log=lambda *_: None)
    runner.run(small_a(), opts(b, workers=2), log=lambda *_: None)
    same_arrays(arrays(Store(a), "T"), arrays(Store(b), "T"))


def test_planning_failure_is_counted_not_simulated(tmp_path):
    c = small_a()[0]
    tight = replace(c, spec=c.spec.with_(values=(("s_pool", 0.001),)), scenarios=BASELINE)
    out = runner.run([tight], opts(tmp_path), log=lambda *_: None)
    rows = {r["policy"]: r for r in Store(tmp_path).rows("T")}
    assert rows["P8"]["status"] == "failed" and rows["P8"]["failure"] == "infeasible"
    assert rows["P2"]["status"] == "done" and rows["P2"]["over_capacity"] == "True"     # flagged, never repaired
    assert out["planning_failures"].get("infeasible", 0) >= 1


def test_simulation_error_is_classified(tmp_path, monkeypatch):
    def boom(payload):
        raise RuntimeError("forced")
    monkeypatch.setattr(runner, "_sim", boom)
    runner.run(small_a(), opts(tmp_path), log=lambda *_: None)
    rows = Store(tmp_path).rows("T")
    assert rows and all(r["status"] == "failed" and r["failure"] == "simulation_error" for r in rows)
    assert "forced" in rows[0]["error"]


def test_layer_b_with_the_oracle(tmp_path):
    c = design.layer_b(arms=("opus",), comonotone=False)[0]
    cell = replace(c, layer="TB", policies=("P8", "oracle"), scenarios=BASELINE)
    out = runner.run([cell], opts(tmp_path), log=lambda *_: None)
    rows = {r["policy"]: r for r in Store(tmp_path).rows("TB")}
    assert rows["oracle"]["status"] == "done" and rows["P8"]["status"] == "done"
    assert rows["oracle"]["sim_instance"] == "per-seed"      # each replication has its own true instance
    again = runner.run([cell], opts(tmp_path), log=lambda *_: None)
    assert again["plan_jobs"] == 0                           # the oracles come from the cache on resume
    assert out["replications"] == 4


def test_single_firm_runs_two_pools(tmp_path):
    c = next(x for x in design.added(arms=("opus",)) if x.label.startswith("single-firm"))
    cell = replace(c, layer="TS", policies=("P5", "P8"), scenarios=BASELINE)
    runner.run([cell], opts(tmp_path, R=1), log=lambda *_: None)
    st = Store(tmp_path)
    rows = st.rows("TS")
    assert all(r["status"] == "done" for r in rows)
    z = st.load_group(tmp_path / rows[0]["file"])
    assert z["utilisation"].shape == (1, 2)                  # E1-E2's pool and E3's own pool


def test_a_store_refuses_other_run_options(tmp_path):
    cell = replace(design.stability(arms=("opus",))[1], layer="TP", policies=("P2",))
    runner.run([cell], opts(tmp_path), log=lambda *_: None)
    other = opts(tmp_path)
    other.sim_values = (("warmup_months", 2), ("measured_months", 6))
    with pytest.raises(ValueError, match="other options"):
        runner.run([cell], other, log=lambda *_: None)
    runner.run([cell], opts(tmp_path), log=lambda *_: None)          # the same options: allowed


def test_each_cell_takes_the_R_of_its_key(tmp_path):
    """The robustness layer mixes A cells and C cells, so R comes per replication key (ADR 0022, decision 11)."""
    a = small_a()[0]
    c = replace(design.layer_c(arms=("opus",))[0], layer="T", policies=("P6", "P8"))
    o = opts(tmp_path, R=9)
    o.R_by_key = {"A": 2, "C": 1}
    out = runner.run([a, c], o, log=lambda *_: None)
    assert out["replications"] == 2 * 2 * 2 + 2 * 1 * 1
    rows = Store(tmp_path).rows("T")
    by = {r["label"]: r for r in rows}
    assert {r["R"] for r in rows if r["label"] == a.label} == {"2"} and by[a.label]["seed_last"] == "100002"
    assert {r["R"] for r in rows if r["label"] == c.label} == {"1"} and by[c.label]["seed_last"] == "100001"
    z = Store(tmp_path).load_group(tmp_path / by[c.label]["file"])
    assert list(z["seeds"]) == [100001]
    assert runner.run([a, c], o, log=lambda *_: None)["replications"] == 0       # resumes across keys


def test_stores_can_share_one_plan_cache(tmp_path):
    shared = tmp_path / "plans"
    a, b = opts(tmp_path / "s1"), opts(tmp_path / "s2", R=1)
    a.plan_dir = b.plan_dir = shared
    first = runner.run(small_a(), a, log=lambda *_: None)
    second = runner.run(small_a(), b, log=lambda *_: None)
    assert first["plan_jobs"] == 1 and second["plan_jobs"] == 0          # the second store plans nothing
    assert not (tmp_path / "s2" / "raw" / "plans").exists()


def test_status_counts_and_projection(tmp_path):
    from experiments import status
    runner.run(small_a(), opts(tmp_path), log=lambda *_: None)
    rows = {r["layer"]: r for r in status.status(tmp_path)}
    t = rows["T"]
    assert (t["groups"], t["done"], t["failed"], t["replications"]) == (4, 4, 0, 8)
    assert t["sec_per_rep"] > 0 and t["plans"] == 2
    assert set(t) == {"layer", "groups", "done", "failed", "failures", "over_capacity", "nonfinite_groups",
                      "invalid_reps", "replications", "sec_per_rep", "plans", "sec_per_plan"}   # no cost
    proj = status.projection({"A": 2.0}, {"A": 10, "B": 10, "C": 5}, workers=2, arms=("opus",))
    a = next(p for p in proj if p["layer"] == "A")
    assert a["groups"] == 14 * 6 and a["replications"] == 14 * 6 * 10 and a["hours"] == round(840 * 2 / 2 / 3600, 1)


def test_audit_of_a_finished_store(tmp_path):
    from experiments import status
    cells = small_a() + [replace(design.stability(arms=("opus",))[1], layer="T", policies=("P2",))]
    runner.run(cells, opts(tmp_path), log=lambda *_: None)
    a = status.audit(tmp_path, {"A": 2}, cells=cells)
    assert a["n_problems"] == 0 and a["extra_rows"] == a["rewritten"] == a["orphans"] == a["manifest_changed"] == 0
    assert a["layers"] == [dict(layer="T", groups=5, done=5, failed=0, missing=0, bad=0, replications=8,
                                megabytes=a["layers"][0]["megabytes"])]
    assert set(a["provenance"]) == {"commit", "python", "numpy", "scipy", "highs"}
    assert status.audit(tmp_path, {"A": 3}, cells=cells)["n_problems"] == 4          # not the R of the rule
    f = tmp_path / next(r["file"] for r in Store(tmp_path).rows("T") if r["file"])
    f.write_bytes(f.read_bytes() + b"x")                                             # a damaged file
    damaged = status.audit(tmp_path, {"A": 2}, cells=cells)
    assert damaged["n_problems"] == 1 and damaged["problems"][0][0] == "row hash;manifest"
    other = replace(cells[0], label="never run")
    other = replace(other, spec=other.spec.with_(values=(("s_pool", 0.5),)))
    assert status.audit(tmp_path, {"A": 2}, cells=[other])["layers"][0]["missing"] == 4


def test_plan_level_cells_write_rows_only(tmp_path):
    c = design.stability(arms=("opus",))[1]
    cell = replace(c, layer="TP", policies=("P2", "P8"))
    out = runner.run([cell], opts(tmp_path), log=lambda *_: None)
    rows = Store(tmp_path).rows("TP")
    assert out["replications"] == 0 and len(rows) == 2 and all(r["status"] == "done" for r in rows)
    assert all(r["plan_hash"] for r in rows)
