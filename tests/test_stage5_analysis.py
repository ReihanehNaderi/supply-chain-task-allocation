"""The Stage 5 analysis recovers known quantities from simulated responses (written before the data)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import stage5_analysis as sa  # noqa: E402


def row(arm, iid, correct, *, arch="A3", var="domestic", rep=0, conf=0.8, thread=None, step=None, status="ok",
        **extra):
    return {"arm": arm, "instance_id": iid, "archetype": arch, "variant": var, "repetition": rep,
            "correct": correct, "failed": status != "ok", "status": status, "confidence": conf if status == "ok" else None,
            "thread_id": thread, "step": step, "cost_usd": 0.001, "prompt_tokens": 500, "completion_tokens": 300,
            "meta": {}, **extra}


def test_wilson_and_auroc_known_values():
    p, lo, hi = sa.wilson(10, 100)
    assert p == 0.1 and lo == pytest.approx(0.0552, abs=1e-3) and hi == pytest.approx(0.1744, abs=1e-3)
    assert sa.auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert sa.auroc([0.5, 0.5], [True, False]) == 0.5


def test_error_rate_counts_failures_as_errors_and_recovers_the_rate():
    rng = random.Random(1)
    rows = [row("m", f"i{k}", rng.random() > 0.2) for k in range(2000)]
    rows += [row("m", f"f{k}", False, status="truncated") for k in range(50)]
    t = sa.error_rates(rows)[0]
    assert t["n"] == 2050 and t["failures"] == 50
    assert float(t["error_rate"]) == pytest.approx((sum(not r["correct"] for r in rows)) / 2050, abs=1e-4)
    assert abs(float(t["error_rate"]) - (0.2 * 2000 + 50) / 2050) < 0.03


def test_informative_confidence_gives_high_auroc_and_flat_confidence_gives_half():
    rng = random.Random(2)
    good, flat = [], []
    for k in range(600):
        y = rng.random() > 0.3
        good.append(row("good", f"i{k}", y, conf=min(1, max(0, (0.8 if y else 0.4) + rng.gauss(0, 0.1)))))
        flat.append(row("flat", f"i{k}", y, conf=0.9))
    t = {r["arm"]: r for r in sa.error_rates(good + flat)}
    assert float(t["good"]["auroc"]) > 0.9
    assert float(t["flat"]["auroc"]) == pytest.approx(0.5)


def test_auroc_not_reported_with_too_few_errors():
    rows = [row("m", f"i{k}", k >= 5) for k in range(100)]  # 5 errors
    assert sa.error_rates(rows)[0]["auroc"] == "NR"


def test_cross_arm_association_is_detected_and_absent_when_independent():
    rng = random.Random(3)
    rows = []
    for k in range(3000):
        hard = rng.random() < 0.2
        rows.append(row("a", f"i{k}", not (hard and rng.random() < 0.9) and rng.random() > 0.02))
        rows.append(row("b", f"i{k}", not (hard and rng.random() < 0.9) and rng.random() > 0.02))
        rows.append(row("c", f"i{k}", rng.random() > 0.2))
    t = {(r["arm_1"], r["arm_2"]): r for r in sa.cross_arm(rows)}
    assert float(t[("a", "b")]["phi"]) > 0.5
    assert abs(float(t[("a", "c")]["phi"])) < 0.05


def test_thread_dependence_detects_a_shared_factor():
    rng = random.Random(4)
    rows = []
    for t in range(600):
        shared = rng.random() < 0.15
        for s in range(1, 8):
            wrong = rng.random() < (0.5 if shared else 0.05)
            rows.append(row("dep", f"x{t}-{s}", not wrong, thread=f"T{t}", step=s))
            rows.append(row("ind", f"x{t}-{s}", rng.random() > 0.12, thread=f"T{t}", step=s))
    t = {r["arm"]: r for r in sa.thread_dependence(rows)}
    assert float(t["dep"]["mean_pairwise_correlation"]) > 0.15
    assert abs(float(t["ind"]["mean_pairwise_correlation"])) < 0.05


def test_staleness_shares_add_up():
    rows = [row("m", f"c{k}", k % 3 == 0, arch="A2", var="policy-returns-partial", stale=k % 3 == 1,
                condition="partial") for k in range(90)]
    t = sa.staleness(rows)[0]
    shares = float(t["new_rule_share"]) + float(t["stale_share"]) + float(t["other_share"])
    assert shares == pytest.approx(1.0, abs=1e-3)  # each share is written with four decimals
    assert float(t["stale_share"]) == pytest.approx(1 / 3, abs=1e-4)


def test_consistency_uses_only_instances_with_all_three_runs():
    rows = []
    for k in range(100):
        for rep in (0, 1, 2):
            rows.append(row("m", f"i{k}", (k % 10 != 0) or rep == 0, rep=rep))
    rows.append(row("m", "single", True))
    t = sa.consistency(rows)[0]
    assert t["instances_repeated"] == 100 and float(t["identical_correctness_share"]) == pytest.approx(0.9)


def test_merge_keeps_one_row_per_call_and_sets_infrastructure_failures_aside():
    rows = [row("m", "i1", False, status="http_error", infrastructure=True),   # outage in the pilot
            row("m", "i1", True),                                              # same call made again
            row("m", "i2", False, status="truncated", infrastructure=False),  # a model failure
            row("m", "i2", False, status="truncated", infrastructure=False),  # same row in a later file
            row("m", "i3", False, status="account_error", infrastructure=True)]
    kept, missing = sa.merge(rows)
    assert {(r["instance_id"], r["status"]) for r in kept} == {("i1", "ok"), ("i2", "truncated")}
    assert [r["instance_id"] for r in missing] == ["i3"]
    t = sa.error_rates(kept)[0]
    assert t["n"] == 2 and t["errors"] == 1  # the truncated reply is an error; the outage is not


def test_m4_completion_error_and_cost_ratio():
    rows = [row("m", f"A3-domestic-{k:04d}", True) for k in range(20)]
    eps = [{"arm": "m", "instance_id": f"A3-domestic-{k:04d}", "status": "completed" if k < 15 else "not_completed",
            "turns": 4, "cost_usd": 0.004, "score": {"correct": k < 12}} for k in range(20)]
    t = sa.m4(eps, rows)[0]
    assert float(t["pi"]) == 0.75 and float(t["e_A"]) == pytest.approx(3 / 15)
    assert float(t["kappa_cost_ratio"]) == pytest.approx(4.0)


def test_defect_review_lists_only_unanimous_identical_wrong_answers():
    import stage5_defect_review as dr
    arms = ["a", "b", "c"]
    scored = [row(x, "A3-domestic-0001", False) for x in arms]                       # same wrong answer: listed
    scored += [row(x, "A3-domestic-0002", False) for x in arms]                      # different wrong answers
    scored += [row("a", "A3-domestic-0003", True)] + [row(x, "A3-domestic-0003", False) for x in "bc"]
    scored += [row(x, "A2-policy-tolerance-0001-none", False, arch="A2", condition="none") for x in arms]
    ans = {"decision": "block", "discrepancies": ["tax_error", "item_not_ordered"]}
    calls = [{"arm": x, "instance_id": "A3-domestic-0001", "status": "ok",
              "answer": {**ans, "discrepancies": list(reversed(ans["discrepancies"])) if x == "b" else ans["discrepancies"],
                         "confidence": 0.5 + 0.1 * k}} for k, x in enumerate(arms)]
    calls += [{"arm": x, "instance_id": "A3-domestic-0002", "status": "ok",
               "answer": {"decision": "block", "discrepancies": [d]}} for x, d in zip(arms, ["tax_error", "tax_error", "duplicate_invoice"])]
    calls += [{"arm": x, "instance_id": "A2-policy-tolerance-0001-none", "status": "ok",
               "answer": {"decision": "approve", "discrepancies": []}} for x in arms]
    out = dr.unanimous_wrong(scored, calls, arms)
    assert [r["instance_id"] for r in out] == ["A3-domestic-0001"]


def test_a1_language_strata_come_from_the_instances_and_cross_arm_is_nr_without_errors():
    rows = [row("x", f"A1-post_cutoff-{k:04d}", k % 2 == 0, arch="A1", var="post_cutoff") for k in range(6)]
    langs = {f"A1-post_cutoff-{k:04d}": ("fi" if k < 3 else "de") for k in range(6)}
    t = [r for r in sa.a1_strata(rows, langs) if r["by"] == "language"]
    assert sorted((r["group"], r["n"]) for r in t) == [("de", 3), ("fi", 3)]
    shared = [row("p", f"A3-domestic-{k:04d}", True) for k in range(20)]           # p is never wrong
    shared += [row("q", f"A3-domestic-{k:04d}", k < 15) for k in range(20)]
    c = sa.cross_arm(shared)[0]
    assert c["phi"] == "NR" and c["yule_q"] == "NR" and c["only_2_wrong"] == 5


