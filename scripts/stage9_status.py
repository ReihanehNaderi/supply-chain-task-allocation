"""Blinded status of a Stage 9 store: counts, failure classes and timing per layer, and the projected time of the
layers at given R (ADR 0022, decisions 12-14). It reads only the cell rows: never a cost, a J or a mode.

Usage (from the project root):
    python scripts/stage9_status.py results/stage9-liveness
    python scripts/stage9_status.py results/stage9-liveness --R-A 50 --R-B 50 --R-C 20 --workers 6
    python scripts/stage9_status.py results/stage9 --audit      (a finished store, at the R of its seed rule)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import status  # noqa: E402


def table(rows: list) -> None:
    if not rows:
        print("(no rows)")
        return
    keys = list(rows[0])
    print("  ".join(keys))
    for r in rows:
        print("  ".join(str(r[k]) for k in keys))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store")
    ap.add_argument("--R-A", type=int)
    ap.add_argument("--R-B", type=int)
    ap.add_argument("--R-C", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--audit", action="store_true",
                    help="check every designed group against the store, at the R of <store>/seed-rule.json")
    args = ap.parse_args()
    if args.audit:
        rule = json.loads((Path(args.store) / "seed-rule.json").read_text(encoding="utf-8"))
        R_by_key = {k[-1]: int(rule[k]["R"]) for k in ("R_A", "R_B", "R_C")}
        a = status.audit(Path(args.store), R_by_key, R_pilot=int(rule["R_A"]["R0"][0]))
        table(a["layers"])
        print()
        for k in ("n_problems", "extra_rows", "rewritten", "manifest_rows", "manifest_changed", "orphans", "plans",
                  "plan_megabytes", "provenance"):
            print(f"{k}: {a[k]}")
        for p in a["problems"]:
            print("problem:", p)
        sys.exit(1 if a["n_problems"] else 0)
    rows = status.status(Path(args.store))
    table(rows)
    if args.R_A and args.R_B and args.R_C:
        timing = {r["layer"]: r["sec_per_rep"] for r in rows if r["sec_per_rep"] != ""}
        proj = status.projection(timing, {"A": args.R_A, "B": args.R_B, "C": args.R_C}, args.workers)
        print()
        table(proj)
        total = sum(p["hours"] for p in proj if p["hours"] != "")
        print(f"total: {sum(p['replications'] for p in proj)} replications, about {total:.0f} hours "
              f"({total / 24:.1f} days) on {args.workers} workers")


if __name__ == "__main__":
    main()
