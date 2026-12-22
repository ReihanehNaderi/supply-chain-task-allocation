"""Defect review of a Stage 5 run (ADR 0018, decision 11).

Lists every instance on which all three LLM arms gave the same answer and that answer differs from the
truth. Such a case is inspected by hand before the main grid: either the models share an error, or the
truth or its rule text is defective. A confirmed defect is fixed and recorded in ADR 0018; model errors
are never "fixed". A2 cases in the "none" condition are left out: there the old rule is all the model
has, so a unanimous stale answer is the expected result, not a defect.

Answers are compared without their confidence, with lists in a canonical order.

Usage (from the project root):
    python scripts/stage5_defect_review.py <run_id> [--out results/stage5-pilot/defect-review.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from instances.common import read_jsonl  # noqa: E402

LOGS = REPO / "results" / "experiment_logs"
INSTANCES = REPO / "data" / "instances"


def canonical(x):
    """An answer without its confidence; lists sorted, so that order does not count as a difference."""
    if isinstance(x, dict):
        return {k: canonical(v) for k, v in sorted(x.items()) if k != "confidence"}
    if isinstance(x, list):
        return sorted((canonical(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True))
    return x


def unanimous_wrong(scored: list[dict], calls: list[dict], arms: list[str]) -> list[dict]:
    """Instances (repetition 0) answered by every arm, wrong for every arm, with one common answer."""
    wrong = defaultdict(dict)
    for r in scored:
        if r["repetition"] == 0 and r["arm"] in arms and not r["failed"] and not r.get("correct"):
            if r["archetype"] == "A2" and r.get("condition") == "none":
                continue
            wrong[r["instance_id"]][r["arm"]] = r
    answers = {(c["arm"], c["instance_id"]): c.get("answer") for c in calls
               if c.get("repetition", 0) == 0 and c.get("status") == "ok"}
    out = []
    for iid, by_arm in sorted(wrong.items()):
        if set(by_arm) != set(arms):
            continue
        given = [canonical(answers.get((a, iid))) for a in arms]
        if given[0] is not None and all(g == given[0] for g in given):
            r = by_arm[arms[0]]
            out.append({"instance_id": iid, "archetype": r["archetype"], "variant": r["variant"],
                        "common_answer": json.dumps(given[0], ensure_ascii=False, sort_keys=True)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--out", default=str(REPO / "results" / "stage5-pilot" / "defect-review.csv"))
    a = ap.parse_args()
    scored = read_jsonl(LOGS / f"{a.run_id}-scored.jsonl")
    calls = read_jsonl(LOGS / f"{a.run_id}.jsonl")
    meta = json.loads((LOGS / f"{a.run_id}-meta.json").read_text(encoding="utf-8"))
    truth = {r["instance_id"]: r["truth"] for p in INSTANCES.glob("*.jsonl") for r in read_jsonl(p)}
    rows = unanimous_wrong(scored, calls, meta["arms"])
    for r in rows:
        r["truth"] = json.dumps(truth[r["instance_id"]], ensure_ascii=False, sort_keys=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["instance_id", "archetype", "variant", "common_answer", "truth"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} unanimous wrong answers {dict(Counter((r['archetype'], r['variant']) for r in rows))} -> {out}")


if __name__ == "__main__":
    main()
