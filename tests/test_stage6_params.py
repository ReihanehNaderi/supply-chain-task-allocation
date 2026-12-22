"""Tests of the Stage 6 parameter tables (ADR 0019; scripts/build_stage6_params.py)."""

from __future__ import annotations

import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

CAL = Path("data/calibrated_params")
PARAMS = CAL / "stage6-parameters.csv"
TASKS = CAL / "stage6-task-parameters.csv"
SWEEPS = CAL / "stage6-sweeps.csv"
SOURCES = Path("data/raw/stage6-sources.csv")
ASSUMPTIONS = Path("data/raw/stage6-assumptions.csv")
CATALOGUE = Path("data/raw/task-catalogue.csv")

PROBABILITY_UNITS = {"probability", "errors per case", "errors per completed case"}


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def test_build_is_reproducible():
    r = subprocess.run([sys.executable, "scripts/build_stage6_params.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_ranges_are_ordered_and_probabilities_bounded():
    for r in rows(PARAMS) + rows(TASKS):
        if r["base"] == "":
            continue
        b, lo, hi = float(r["base"]), float(r["low"]), float(r["high"])
        assert lo <= b <= hi, r
        if r["unit"] in PROBABILITY_UNITS:
            assert 0 <= lo and hi <= 1, r


def test_sourced_rows_cite_eligible_calibration_values():
    src = {r["value_id"]: r for r in rows(SOURCES)}
    for r in rows(PARAMS):
        if not r["provenance"].startswith("sourced"):
            continue
        vids = [v for v in r["value_ids"].split() if v.startswith("V")]
        assert vids, r
        for v in vids:
            s = src[v]
            if r["param"] in ("r0_robustness", "o_robustness"):
                assert s["eligible"].startswith("yes"), (r["param"], v)
            else:
                assert s["eligible"].startswith("yes") and s["role"] == "calibration", (r["param"], v)


def test_every_assumption_has_a_reasoning_and_a_range():
    for r in rows(ASSUMPTIONS):
        assert r["reasoning"].strip(), r["id"]
        if r["base"]:
            b, lo, hi = float(r["base"]), float(r["low"]), float(r["high"])
            assert lo <= b <= hi, r["id"]


def test_reviewer_constraints():
    p = {(r["param"], r["scope"]): r for r in rows(PARAMS)}
    b0, bmax, m = p[("beta0", "reviewer")], p[("beta_max", "pool")], p[("m", "reviewer")]
    assert float(b0["high"]) <= float(bmax["low"]), "beta0 range must lie below the cap"
    # The model caps the reviewer's error on AI-error cases at min(1, m q) (the model of article Section 3 and online supplement S1).
    # The cap must not bind at the base values; it may bind at the high corners of the sweeps.
    m_base = float(m["base"])
    for r in rows(TASKS):
        if r["param"] == "q (= eH)":
            assert m_base * float(r["base"]) < 1.0, (r["task_id"], "m q >= 1 at the base values")


def test_every_task_has_what_its_modes_need():
    need = {"M0": {"h0", "q (= eH)"}, "M1": {"phi_i"}, "M3": {"hR", "eAI"}, "M2a": {"eAI", "A"}, "M4": {"pi", "eA", "kappa"}}
    have = defaultdict(set)
    for r in rows(TASKS):
        have[r["task_id"]].add(r["param"])
    for t in rows(CATALOGUE):
        for mode in t["feasible_modes"].split():
            for prm in need.get(mode, set()):
                assert prm in have[t["task_id"]], (t["task_id"], mode, prm)


def test_ai_parameters_are_never_pooled_across_arms():
    for r in rows(PARAMS):
        if r["param"] in ("eAI", "A", "cAI", "pi", "eA", "kappa", "eAI_regime"):
            assert r["arm"], r
    for r in rows(TASKS):
        if r["param"] in ("eAI", "A", "cAI", "pi", "eA", "kappa") or r["param"].startswith("eAI_regime"):
            assert r["arm"], r


def test_robustness_scenario_matches_parameters():
    p = {(r["param"], r["scope"]): r for r in rows(PARAMS)}
    scen = [r for r in rows(SWEEPS) if r["sweep_id"] == "SCEN-ROBUST"][0]
    assert scen["levels_1"] == p[("r0_robustness", "pre-specified reviewer")]["base"]
    assert scen["levels_2"] == p[("o_robustness", "pre-specified reviewer")]["base"]


# --- the reviewer evidence table (scripts/reviewer_evidence.py; ADR 0015 amendment 1)
EVIDENCE = CAL / "stage6-reviewer-evidence.csv"


def test_reviewer_evidence_is_reproducible():
    r = subprocess.run([sys.executable, "scripts/reviewer_evidence.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_reviewer_evidence_lists_every_r0_and_o_row():
    expected = {r["value_id"] for r in rows(SOURCES) if r["symbol"] in ("r0", "o")}
    listed = [r["value_id"] for r in rows(EVIDENCE)]
    assert sorted(listed) == sorted(expected)
    for r in rows(EVIDENCE):
        src = next(s for s in rows(SOURCES) if s["value_id"] == r["value_id"])
        assert (r["regime"] == "excluded") == (not src["eligible"].startswith("yes")), r["value_id"]


def test_reviewer_evidence_in_sample_flags_match_the_parameters():
    p = {(r["param"], r["scope"]): r for r in rows(PARAMS)}
    v1 = set(p[("r0_robustness", "pre-specified reviewer")]["value_ids"].split()) | \
        set(p[("o_robustness", "pre-specified reviewer")]["value_ids"].split())
    v2_ids = set(p[("beta0", "reviewer")]["value_ids"].split()) | set(p[("m", "reviewer")]["value_ids"].split())
    src = {r["value_id"]: r for r in rows(SOURCES)}
    v2_keys = {src[v]["zotero_key"] for v in v2_ids}
    for r in rows(EVIDENCE):
        if r["regime"] == "excluded":
            continue
        assert (r["v1_in_sample"] == "yes") == (r["value_id"] in v1), r["value_id"]
        same = src[r["value_id"]]["zotero_key"] in v2_keys
        assert ("same study" in r["v2_in_sample"]) == same, r["value_id"]
