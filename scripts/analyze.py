"""The Stage 9 analysis, written and frozen before any calibrated result (ADR 0022; CLAUDE.md §9).

Subcommands (from the project root):
    python scripts/analyze.py tables <store> --out <dir>    # every table and verdict as CSV (Stage 10)
    python scripts/analyze.py seed-rule <store>             # Step 4: R from the pilot (only R is written)
    python scripts/analyze.py warmup <store> --workers 6    # Step 4: the calibrated MSER-5 check (R3)
    python scripts/analyze.py freeze                        # record the SHA-256 of the frozen files
Add --synthetic for a store of synthetic stand-ins (smoke runs, the dress rehearsal).

The freeze guard: on a calibrated store, every subcommand refuses to run unless the frozen files are unchanged
since `data/experiments/analysis-freeze.json` (SHA-256 with line endings normalised to LF).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

FROZEN = ("src/experiments/stats.py", "src/experiments/analysis.py", "src/experiments/pilot.py", "scripts/analyze.py")
FREEZE = ROOT / "data" / "experiments" / "analysis-freeze.json"


def file_hash(rel: str) -> str:
    text = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text).hexdigest()


def freeze_record() -> dict:
    return {rel: file_hash(rel) for rel in FROZEN}


def frozen_ok() -> tuple:
    if not FREEZE.exists():
        return False, "no freeze record (data/experiments/analysis-freeze.json)"
    rec = json.loads(FREEZE.read_text(encoding="utf-8"))["files"]
    changed = [rel for rel in FROZEN if rec.get(rel) != file_hash(rel)]
    return (not changed), ("changed since the freeze: " + ", ".join(changed) if changed else "frozen files unchanged")


def guard(synthetic: bool) -> None:
    if synthetic:
        return
    ok, msg = frozen_ok()
    if not ok:
        sys.exit(f"refused: calibrated data are analysed only by the frozen analysis ({msg}; ADR 0022, decision 13)")


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["empty"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("tables", "seed-rule", "warmup", "freeze"))
    ap.add_argument("store", nargs="?")
    ap.add_argument("--out", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--arms", default="opus,gemini,luna")
    ap.add_argument("--B", type=int, default=None, help="bootstrap draws (default: the pre-registered value)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup-values", default="", help="simulator values for a synthetic warm-up (key=value,...)")
    ap.add_argument("--plan-q", type=int, default=None, help="the runner's planning-q override (smoke and dress runs)")
    args = ap.parse_args()
    if args.command == "freeze":
        FREEZE.parent.mkdir(parents=True, exist_ok=True)
        FREEZE.write_text(json.dumps(dict(adr="ADR 0022, decision 13", date=date.today().isoformat(),
                                          normalisation="SHA-256 of the file with CRLF replaced by LF",
                                          files=freeze_record()), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FREEZE.relative_to(ROOT)}")
        for rel, h in freeze_record().items():
            print(f"  {h}  {rel}")
        return
    if not args.store:
        ap.error("a store directory is required")
    guard(args.synthetic)
    from experiments import analysis, pilot, stats
    builder = None
    if args.synthetic:
        from exp_helpers import synthetic_builder
        builder = synthetic_builder
    arms = tuple(a for a in args.arms.split(",") if a)
    store = Path(args.store)
    if args.command == "tables":
        out = Path(args.out) if args.out else store / "analysis"
        res = analysis.run(store, arms, builder, B=args.B or stats.B_REPORT, plan_q=args.plan_q)
        for name in analysis.TABLES:
            write_csv(out / f"{name}.csv", res.get(name, []))
        print(f"wrote {len(analysis.TABLES)} tables to {out}")
    elif args.command == "seed-rule":
        res = pilot.seed_rule(store, arms, builder, B=args.B or stats.B_RULE)
        p = pilot.write_seed_rule(store, res)
        print(f"R_A = {res['R_A']['R']}{' (capped)' if res['R_A']['capped'] else ''}; "
              f"R_B = {res['R_B']['R']}{' (capped)' if res['R_B']['capped'] else ''}; "
              f"R_C = {res['R_C']['R']}{' (capped)' if res['R_C']['capped'] else ''}  -> {p}")
    elif args.command == "warmup":
        vals = dict((kv.split("=")[0], float(kv.split("=")[1])) for kv in args.warmup_values.split(",") if kv)
        rows = pilot.warmup_check(store, arms, builder, synthetic=args.synthetic, reps=args.reps,
                                  workers=args.workers, values=vals, plan_q=args.plan_q)
        write_csv(store / "warmup-check.csv", rows)
        final = {}
        for r in rows:
            final[(r["arm"], r["policy"], r["series"])] = r
        worst = max((r["truncation_days"] for r in final.values() if r["valid"]), default=None)
        print(f"warm-up: {sum(r['accepted'] for r in final.values())}/{len(final)} series accepted; largest valid "
              f"truncation point {worst} days -> {store / 'warmup-check.csv'}")


if __name__ == "__main__":
    main()
