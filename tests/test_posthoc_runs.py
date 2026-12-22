"""The two code additions of ADR 0027 (decision 5) are no-ops for every existing cell.

- (a) `simulation.perturb.true_instance` with "+hold:<names>": every value drawn as before, then the held names
  reset to nominal; without it, the truth is bit for bit the Stage 9 truth.
- (b) the post hoc layers of `experiments.design` leave every pre-specified layer and its cell keys unchanged.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import design  # noqa: E402
from simulation.perturb import split_dependence, true_instance  # noqa: E402

STAGE9 = ROOT / "results" / "stage9"
SEED = design.SEED0


def truth(arm: str, dep: str):
    """The true instance as the runner draws it for a Layer B cell (experiments.runner.truth_instance)."""
    spec = design.base_spec(arm)
    return true_instance(arm, SEED, reviewer=spec.reviewer, family=spec.family, jev=spec.jev,
                         regime=dict(spec.regime), values=dict(spec.values) or None, dependence=dep)


def test_split_dependence():
    assert split_dependence("independent") == ("independent", ())
    assert split_dependence("class+hold:eA") == ("class", ("eA",))
    assert split_dependence("independent+hold:eA,pi") == ("independent", ("eA", "pi"))
    for bad in ("both", "independent+hold:", "independent+hold:nonsense"):
        with pytest.raises(ValueError):
            split_dependence(bad)


@pytest.mark.parametrize("dep", ["independent", "class"])
def test_held_truth_differs_only_in_the_agent_error(dep):
    base_true, base_drawn = truth("opus", dep)
    held_true, held_drawn = truth("opus", dep + "+hold:eA")
    nominal = design.build(design.base_spec("opus"))
    assert set(base_drawn) == set(held_drawn)
    for k in base_drawn:
        if k == "eA":
            continue
        assert np.array_equal(np.asarray(base_drawn[k]), np.asarray(held_drawn[k])), k
    assert np.array_equal(held_true.eA, nominal.eA)
    assert not np.array_equal(base_true.eA, nominal.eA)          # Layer B does draw the agent error
    for name in ("V", "L", "eH", "eAI", "pi", "P", "F"):
        assert np.array_equal(getattr(base_true, name), getattr(held_true, name)), name


@pytest.mark.skipif(not (STAGE9 / "raw" / "plans").exists(), reason="the Stage 9 plan cache is not on this machine")
@pytest.mark.parametrize("arm,dep", [("opus", "independent"), ("luna", "class")])
def test_unheld_truth_is_the_stage9_truth(arm, dep):
    """The oracle of every Layer B replication was planned on its true instance and cached under that
    instance's hash: the truth drawn now must hash to a cached oracle plan."""
    h = truth(arm, dep)[0].hash()
    assert list((STAGE9 / "raw" / "plans").glob(f"{h[:24]}-*.json")), "the truth is no longer the Stage 9 truth"


@pytest.mark.skipif(not (STAGE9 / "cells-B.csv").exists(), reason="no Stage 9 store")
@pytest.mark.parametrize("layer", ["A", "B", "C", "sensitivity", "added"])
def test_prespecified_cell_keys_unchanged(layer):
    with open(STAGE9 / f"cells-{layer}.csv", encoding="utf-8", newline="") as f:
        stored = {r["cell"] for r in csv.DictReader(f)}
    assert {c.key() for c in design.cells(layer)} == stored


def test_posthoc_layers_are_separate():
    assert "posthoc-A-lifted" in design.LAYERS and "posthoc-B-holdeA" in design.LAYERS
    assert not any(name.startswith("posthoc") for name in design.PRESPECIFIED)
    r1, r2 = design.cells("posthoc-A-lifted"), design.cells("posthoc-B-holdeA")
    assert len(r1) == 3 and len(r2) == 6
    assert all(c.spec.levers == (("ai_accuracy", (1.0, True)),) and c.truth == ("nominal",) for c in r1)
    assert all(c.truth[1].endswith("+hold:eA") and "oracle" in c.policies for c in r2)
    assert all(c.scenarios == design.BASELINE + design.REGIME for c in r1 + r2)
    b_keys = {c.key() for c in design.cells("B")}
    assert not b_keys & {c.key() for c in r2}


def test_sensitivity_layers_are_separate_and_change_one_value():
    """ADR 0029, decision 5: the two sensitivity layers sit outside the pre-specified design, at baseline with the
    seeds of Layer A, and each spec differs from the base spec in its one value only."""
    assert not {"posthoc-C-reviewer", "posthoc-D-tail"} & set(design.PRESPECIFIED)
    c, d = design.cells("posthoc-C-reviewer"), design.cells("posthoc-D-tail")
    assert len(c) == 6 and len(d) == 18 and all(x.scenarios == design.BASELINE and x.rkey == "A" for x in c + d)
    assert all(x.policies == ("P4", "P6", "P8") for x in c) and all(x.policies == ("P6", "P8") for x in d)
    for x in c + d:
        base = design.base_spec(x.arm)
        (name, value), = x.spec.values
        assert x.spec.with_(values=()) == base and name in ("m", "lam", "alpha")
    assert {dict(x.spec.values)["m"] for x in c} == set(design.REVIEWER_M)
    a_keys = {x.key() for x in design.cells("A")}
    assert not a_keys & {x.key() for x in c + d}


def test_a_complementary_reviewer_can_beat_both_parts_and_the_derived_one_cannot():
    """The approval error e(1 - r) + (1 - e) o with r = (1 - min(1, m q)) delta and o = q delta
    (core.reviewer_r_o): with m >= 1 it never falls below min(e, q) (the bound of Section 3.3); with m < 1 it can,
    which is what run C of ADR 0029 tests."""
    from allocation.core import Reviewer, reviewer_r_o

    def m3_error(e, q, d, m):
        r, o = reviewer_r_o(np.array([q]), d, Reviewer("derived", beta0=0.483, s=0.18, beta_max=0.8, rho0=0.7, m=m), m=m)
        return float(e * (1 - r[0]) + (1 - e) * o[0])

    grid = [(e, q, d) for e in (0.01, 0.1, 0.3, 0.6) for q in (0.02, 0.1, 0.3) for d in (0.3, 0.517, 1.0)]
    for m in (1.0, 1.83, 3.66):
        assert all(m3_error(e, q, d, m) >= min(e, q) - 1e-12 for e, q, d in grid)
    assert any(m3_error(e, q, d, 0.0) < min(e, q) - 1e-9 for e, q, d in grid)


def test_lifted_instance_lifts_only_zero_rates():
    base = design.build(design.base_spec("opus"))
    lifted = design.build(design.cells("posthoc-A-lifted", ("opus",))[0].spec)
    for name in ("eAI", "eA"):
        b, l_ = getattr(base, name), getattr(lifted, name)
        assert np.array_equal(b[b > 0], l_[b > 0])
        assert np.all(l_[b == 0] > 0)
    assert np.array_equal(base.L, lifted.L) and np.array_equal(base.V, lifted.V)


POSTHOC = ROOT / "results" / "stage11-posthoc"


@pytest.mark.skipif(not (POSTHOC / "raw").exists(), reason="the raw post hoc store is not on this machine")
def test_the_posthoc_store_passes_its_audit():
    """The audit of Stage 11 (scripts/posthoc_audit.py): every group done against the design, hashes equal to
    the manifests, the R2 seeds those of Layer B, the R1 instances distinct, the freeze record intact and the code
    older than its launch."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from posthoc_audit import audit

    failed = [r for r in audit(POSTHOC) if not r["ok"]]
    assert failed == []


def test_the_written_audit_is_all_green():
    """The audit table kept with the results (it travels without the raw files)."""
    with open(POSTHOC / "audit.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(r["ok"] == "True" for r in rows)
    assert {"posthoc-A-lifted: groups done", "posthoc-B-holdeA: groups done"} <= {r["check"] for r in rows}


def test_the_public_run_log_names_no_local_path():
    text = (POSTHOC / "run-log.txt").read_text(encoding="utf-8")
    assert "Users" not in text and "python.exe" not in text


def _rows(name):
    with open(POSTHOC / "analysis" / f"{name}.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _cls(layer, comparison, **match):
    return [r["cls"] for r in _rows("paired") if r["layer"] == layer and r["comparison"] == comparison
            and all(r[k] == v for k, v in match.items())]


def test_the_words_of_section_6_7_about_r1():
    """Each statement of R1 in words, in the article's post hoc subsection (Section 6) and in Supplement S5.7 and S5.9, checked against the table."""
    lifted = "posthoc-A-lifted"
    assert all(r["M4"] == "0" for r in _rows("modes") if r["layer"] == lifted and r["policy"] == "P8")
    for comp in ("P8-vs-P1", "P8-vs-P2", "P8-vs-P3", "P8-vs-P4", "P8-vs-P5", "P8-vs-P-Mahala", "P8-vs-P7",
                 "P8-vs-P8-c"):
        assert set(_cls(lifted, comp)) == {"better"}, comp
    assert set(_cls(lifted, "P8-vs-P5-r", arm="opus") + _cls(lifted, "P8-vs-P5-r", arm="gemini")) == {"equivalent"}
    assert set(_cls(lifted, "P8-vs-P5-r", arm="luna")) == {"better"}
    assert set(_cls(lifted, "P8-vs-P6", arm="opus") + _cls(lifted, "P8-vs-P6", arm="gemini")) == {"equivalent"}
    pool = [r["cls"] for r in _rows("criteria") if r["layer"] == lifted and r["comparison"] == "P8-vs-P6"
            and r["criterion"] == "pool_hours"]
    assert pool and set(pool) == {"better"}


def test_the_words_of_section_6_7_about_r2():
    """Each statement of R2 in words, in the article's post hoc subsection (Section 6) and in Supplement S5.9,
    checked against the table."""
    held = "posthoc-B-holdeA"
    for comp in ("P8-vs-P2", "P8-vs-P5-r"):
        for arm in design.LLM_ARMS:
            assert set(_cls(held, comp, label=f"{arm}:independent+hold:eA")) == {"better"}, (comp, arm)
            assert set(_cls(held, comp, label=f"{arm}:class+hold:eA")) == {"inconclusive"}, (comp, arm)
    for arm in design.LLM_ARMS:
        assert set(_cls(held, "P8-vs-P5", label=f"{arm}:independent+hold:eA")) == {"better"}
    assert set(_cls(held, "P8-vs-P5", label="opus:class+hold:eA", basis="base")) == {"worse"}
    assert set(_cls(held, "P8-vs-P5", label="gemini:class+hold:eA")) == {"inconclusive"}
    mahala = [r for r in _rows("paired") if r["layer"] == held and r["comparison"] == "P8-vs-P-Mahala"]
    worse = [r for r in mahala if r["cls"] == "worse"]
    assert len(worse) == 12 and sum("class" in r["label"] for r in worse) > len(worse) / 2
    assert all(r["cls"] != "worse" for r in _rows("paired") if r["layer"] == held
               and r["comparison"] in ("P8-vs-P3", "P8-vs-P4", "P8-vs-P6"))


SENS = ROOT / "results" / "stage11-sensitivity" / "analysis"


def _sens(name):
    with open(SENS / f"{name}.csv", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.skipif(not (SENS / "paired.csv").exists(), reason="no sensitivity analysis tables")
def test_the_words_of_the_sensitivity_paragraph():
    """ADR 0029, Result: each claim of the sensitivity paragraph of the robustness subsection (Section 6) and of its
    values in Supplement S5.6 and S5.8, against its table."""
    tasks = _sens("modes_tasks")
    run_c = [r for r in tasks if r["layer"] == "posthoc-C-reviewer" and r["policy"] in ("P6", "P8")]
    assert run_c and all(r["mode"] != "M3" for r in run_c)               # no approval by P6 or P8
    g_change = [float(r["estimate"]) for r in _sens("vs_layer_a")
                if r["layer"] == "posthoc-C-reviewer" and r["measure"].startswith("G,")]
    assert g_change and all(x == 0.0 for x in g_change)                 # the plans of the main runs
    for arm in design.LLM_ARMS:                                          # lambda 0: identical plans
        lam0 = [r for r in tasks if r["label"] == f"{arm}:lam0"]
        p6 = {r["task"]: r["mode"] for r in lam0 if r["policy"] == "P6"}
        p8 = {r["task"]: r["mode"] for r in lam0 if r["policy"] == "P8"}
        assert p6 and p6 == p8
    paired = [r for r in _sens("paired") if r["layer"] == "posthoc-D-tail" and r["comparison"] == "P8-vs-P6"]
    assert all(r["cls"] == "equivalent" for r in paired if "alpha" in r["label"])   # the level alone: within
    assert any(r["cls"] == "better" for r in paired if r["label"].startswith(("opus", "gemini")))
