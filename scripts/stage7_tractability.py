"""Stage 7 tractability on the calibrated instances: solver status, time and gap only (ADR 0020, decision 9).

For each LLM arm and reviewer version, at all-base, all-low and all-high values, the P8 MILP is solved
on q = 1,000 and q = 2,000 planning scenarios, and scenario v is solved for both rule families. For
each run the CSV records status, seconds, achieved gap, model size, the relative difference between
the MILP's objective and the evaluator's at its solution, the scenario diagnostics (e'/e, and the
largest share of scenarios in which a task's AI error probability is at least 0.99; for the Gamma
family that is the share capped at 1) and, at q = 1,000, P6's convergence. The base family is probit
(ADR 0015 amendment 2); the Gamma family is run at base values as the sensitivity case. It records NO mode, allocation or objective value: those are
Stage 9 results, and the analysis is fixed first.

Usage (from the project root):
    python scripts/stage7_tractability.py            # writes results/stage7-tractability.csv
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from allocation import milp, policies  # noqa: E402
from allocation.data import ARMS, build_instance  # noqa: E402
from allocation.evaluate import evaluate  # noqa: E402
from allocation.scenarios import planning  # noqa: E402

OUT = ROOT / "results" / "stage7-tractability.csv"
FIELDS = ["arm", "reviewer", "levels", "scenario_v", "q", "status", "seconds", "gap", "requested_gap", "nvars",
          "nnz", "model_vs_true_rel_diff", "family", "e_ratio_max", "top_share_max", "p6_converged", "p6_sweeps",
          "p6_seconds", "scipy", "highs", "instance_hash"]


def run(arm, reviewer, levels, regime, values, q, with_p6, family="probit"):
    inst = build_instance(arm, levels={"*": levels}, reviewer=reviewer, regime=regime, values=values, family=family)
    s = planning(inst, q=q, seed=1)
    res = milp.solve(inst, s)
    row = dict(arm=arm, reviewer=reviewer, levels=levels, scenario_v=(regime or {}).get("family", "none"), q=q,
               status=res["status"], seconds=f"{res['seconds']:.2f}",
               gap="" if res["gap"] is None else f"{res['gap']:.2e}", requested_gap=f"{res['requested_gap']:.0e}",
               nvars=res["nvars"], nnz=res["nnz"], e_ratio_max=f"{s.diag['e_ratio_max']:.4f}",
               top_share_max=f"{s.diag['top_share_max']:.4f}", family=inst.family, scipy=res["scipy"], highs=res["highs"],
               instance_hash=res["instance_hash"][:16])
    if res["modes"] is not None:
        true = evaluate(inst, s, res["modes"])["objective"]
        row["model_vs_true_rel_diff"] = f"{abs(res['objective'] - true) / abs(true):.1e}"
    if with_p6:
        t0 = time.perf_counter()
        eq = policies.p6(inst, s)
        row.update(p6_converged=eq["converged"], p6_sweeps=eq["sweeps"], p6_seconds=f"{time.perf_counter() - t0:.2f}")
    return row


def main() -> int:
    rows = []
    for arm in sorted(ARMS):
        for reviewer in ("derived", "global"):
            for levels in ("base", "low", "high"):
                for q in (1000, 2000):
                    rows.append(run(arm, reviewer, levels, None, None, q, with_p6=(q == 1000)))
                    print(arm, reviewer, levels, q, "status", rows[-1]["status"], "s", rows[-1]["seconds"], flush=True)
        rows.append(run(arm, "derived", "base", None, None, 1000, with_p6=False, family="gamma"))
        print(arm, "gamma family", "status", rows[-1]["status"], "s", rows[-1]["seconds"], flush=True)
        for fam, values in (("classification", None), ("company", {"nu": 0.005})):
            rows.append(run(arm, "derived", "base", {"family": fam}, values, 1000, with_p6=True))
            print(arm, "scenario v", fam, "status", rows[-1]["status"], "s", rows[-1]["seconds"], flush=True)
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs written to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
