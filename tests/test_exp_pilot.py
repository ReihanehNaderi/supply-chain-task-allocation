"""The pilot's rules (ADR 0022, decisions 11 and 14; ADR 0021; src/experiments/pilot.py) and the freeze
guard of scripts/analyze.py (decision 13). Synthetic stand-ins only."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from exp_helpers import synthetic_builder  # noqa: E402  (puts src on the path)
from experiments import design, pilot, runner  # noqa: E402
from experiments.design import BASELINE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_required_R_formula():
    assert pilot.required_R(0.010, 20, 0.005, 30) == (80, False)          # 20 x (1 / 0.5)^2
    assert pilot.required_R(0.0051, 20, 0.005, 30) == (30, False)         # 20.8 -> 30: the floor of A and B
    assert pilot.required_R(0.0049, 20, 0.005, 30) == (30, False)
    assert pilot.required_R(0.02, 20, 0.005, 30) == (300, True)           # 320 -> the cap, flagged
    assert pilot.required_R(0.01, 20, 0.01, 20) == (20, False)            # C's floor 20
    assert pilot.required_R(0.0111, 20, 0.01, 20) == (30, False)          # 24.6 -> the next multiple of 10
    assert pilot.required_R(float("nan"), 20, 0.01, 20) == (300, True)


@pytest.fixture(scope="module")
def pilot_store(tmp_path_factory):
    out = tmp_path_factory.mktemp("pilot")
    cs = design.pilot(arms=("opus",))
    core = ("P3", "P4", "P5", "P6", "P7", "P8")
    a = [replace(c, policies=core, scenarios=BASELINE) for c in cs if c.layer == "pilot-A"]
    b = [replace(c, policies=core, scenarios=BASELINE) for c in cs if c.layer == "pilot-B"]
    c_ = [replace(c, policies=("P6", "P8")) for c in cs if c.layer == "pilot-C"][:2]
    opts = runner.Options(R=4, workers=0, out=out, synthetic=True,
                          sim_values=(("warmup_months", 1), ("measured_months", 2)), plan_q=40, eval_q=200,
                          log_every=1e9)
    runner.run(a + b + c_, opts, log=lambda *_: None)
    return out


def test_seed_rule_on_a_synthetic_pilot(pilot_store):
    res = pilot.seed_rule(pilot_store, arms=("opus",), builder=synthetic_builder, B=300)
    for k, floor in (("R_A", 30), ("R_B", 30), ("R_C", 20)):
        assert res[k]["R"] % 10 == 0 and floor <= res[k]["R"] <= 300
        assert res[k]["comparisons"] > 0 and res[k]["R0"] == [4]
    assert res["R_A"]["comparisons"] == 1 * 2 * 5            # one scenario, two bases, five core comparisons
    p = pilot.write_seed_rule(pilot_store, res)
    assert set(json.loads(p.read_text(encoding="utf-8"))) == {"R_A", "R_B", "R_C", "rule"}


def test_warmup_check_on_a_synthetic_pilot(pilot_store):
    rows = pilot.warmup_check(pilot_store, arms=("opus",), builder=synthetic_builder, synthetic=True, reps=3,
                              workers=0, values={"warmup_months": 2, "measured_months": 3}, log=lambda *_: None,
                              plan_q=40)
    first = [r for r in rows if r["s04_factor"] == 2]
    assert {(r["policy"], r["series"]) for r in first} == {(p, s) for p in ("P6", "P8") for s in pilot.WARMUP_SERIES}
    assert all(r["limit_days"] == 40 and r["truncation_days"] >= 0 for r in rows)
    assert set(rows[0]) == {"arm", "policy", "series", "s04_factor", "truncation_days", "valid", "limit_days",
                            "accepted", "first_half_minimiser_days"}       # truncation points only: no cost


# ---- the freeze guard ------------------------------------------------------------------------------------------
def load_analyze():
    spec = importlib.util.spec_from_file_location("analyze_script", ROOT / "scripts" / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_freeze_guard(tmp_path, monkeypatch):
    mod = load_analyze()
    rec = tmp_path / "analysis-freeze.json"
    monkeypatch.setattr(mod, "FREEZE", rec)
    assert mod.frozen_ok()[0] is False                     # no record yet
    rec.write_text(json.dumps(dict(files=mod.freeze_record())), encoding="utf-8")
    assert mod.frozen_ok()[0] is True
    mod.guard(False)                                       # unchanged: allowed
    bad = mod.freeze_record()
    bad["src/experiments/stats.py"] = "0" * 64             # as if the code changed after the freeze
    rec.write_text(json.dumps(dict(files=bad)), encoding="utf-8")
    ok, msg = mod.frozen_ok()
    assert ok is False and "stats.py" in msg
    with pytest.raises(SystemExit):
        mod.guard(False)
    mod.guard(True)                                        # a synthetic store is always allowed


def test_freeze_hash_ignores_line_endings(tmp_path, monkeypatch):
    mod = load_analyze()
    f = tmp_path / "x.py"
    f.write_bytes(b"a = 1\r\nb = 2\r\n")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    h1 = mod.file_hash("x.py")
    f.write_bytes(b"a = 1\nb = 2\n")
    assert mod.file_hash("x.py") == h1
