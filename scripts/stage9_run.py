"""Stage 9 runs: plan and simulate the cells of one or more layers of ADR 0022 (docs/experiments.md).

Results go to results/stage9/ (raw/ is git-ignored and regenerated deterministically; cells-*.csv and
manifest.csv are kept). The log reports counts, status, validity, timing and hashes only: never a plan, a
cost or a policy comparison (ADR 0020 decision 9; ADR 0022 decision 13).

Usage (from the project root):
    python scripts/stage9_run.py all --dry-run              # cell and replication counts; every calibrated
                                                             # instance built once to check its levers (no plan)
    python scripts/stage9_run.py --write-design             # save the Layer C and pilot designs (decision 5)
    python scripts/stage9_run.py all --R 1 --out results/stage9-liveness --plan-dir results/stage9/raw/plans
                                                             # Step 4: liveness (plans into the shared cache)
    python scripts/stage9_run.py pilot --R 20 --workers 6   # Step 4: the pilot (R0 = 20, decision 11)
    python scripts/stage9_run.py A --R 50 --workers 6       # Step 5: a layer at the R of the seed rule
    python scripts/stage9_run.py A --synthetic --quick      # smoke run on synthetic stand-ins (not a result)
    python scripts/stage9_run.py all --synthetic --dress --R 5 --out results/stage9-dress   # the dress rehearsal

Layers: pilot A B C grids robustness sensitivity oat added stability modemap pvmap (or all), and the post hoc
layers of ADR 0027 (posthoc-A-lifted, posthoc-B-holdeA), which 'all' never includes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from experiments import design, runner  # noqa: E402

RKEY_DEFAULT = {"A": 50, "B": 50, "C": 20}        # the dry run's illustration only; the real R comes from the pilot
QUICK = (("warmup_months", 1), ("measured_months", 2))
# the Step 3 dress rehearsal (synthetic only): 2 + 6 months, with every scenario event in measured month 2 (S36),
# inside the short horizon (the base S36 = 24 would leave the scenarios inert)
DRESS = (("warmup_months", 2), ("measured_months", 6), ("shock_month", 2))


def dry_run(layers, arms) -> None:
    total = Counter()
    built, t0 = {}, time.perf_counter()
    for layer in layers:
        cs = design.cells(layer, arms)
        cnt = design.count_groups(cs)
        reps = sum(len(c.policies) * len(c.scenarios) * RKEY_DEFAULT[c.rkey] for c in cs if not c.plan_level)
        for c in cs:
            if c.spec.key() not in built:
                built[c.spec.key()] = design.build(c.spec).hash()[:12]
        print(f"{layer:12s} cells {cnt['cells']:5d}  groups {cnt['groups']:6d}  plan-level cells "
              f"{cnt['plan_cells']:4d}  replications at R_A=R_B=50, R_C=20: {reps:7d}")
        total.update(cells=cnt["cells"], groups=cnt["groups"], reps=reps)
    print(f"{'total':12s} cells {total['cells']:5d}  groups {total['groups']:6d}  replications {total['reps']:7d}")
    print(f"built {len(built)} distinct calibrated instances with their levers in {time.perf_counter() - t0:.0f} s "
          f"(inputs only; nothing planned)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("layers", nargs="*", default=[])
    ap.add_argument("--R", default=None, help="replications per group, or 'auto': the R of each cell's key from "
                                              "<out>/seed-rule.json (the seed rule, ADR 0022 decision 11)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arms", default="opus,gemini,luna")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan-dir", default=None, help="a shared plan cache (default: <out>/raw/plans)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--write-design", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="synthetic stand-ins (smoke runs; not a result)")
    ap.add_argument("--quick", action="store_true", help="short horizons and small planning sets (smoke runs)")
    ap.add_argument("--dress", action="store_true", help="the dress rehearsal: synthetic, 2 + 6 months, q = 100")
    args = ap.parse_args()
    arms = tuple(a for a in args.arms.split(",") if a)
    layers = list(design.PRESPECIFIED) if args.layers == ["all"] else args.layers
    if args.write_design:
        for p in design.write_layer_c_design():
            print(f"wrote {p.relative_to(ROOT)}")
    if args.dry_run:
        dry_run(layers, arms)
        return
    if not layers:
        return
    if args.R is None:
        ap.error("--R is required for a run (the pilot uses 20; the main runs use --R auto)")
    short = args.quick or args.dress
    if (short or args.synthetic) and not (short and args.synthetic):
        ap.error("--quick/--dress and --synthetic go together: a short or synthetic run is never a result")
    out = Path(args.out) if args.out else (ROOT / "results" / ("stage9-smoke" if args.synthetic else "stage9"))
    R_by_key = None
    if str(args.R) == "auto":
        rule = json.loads((out / "seed-rule.json").read_text(encoding="utf-8"))
        R_by_key = {k[-1]: int(rule[k]["R"]) for k in ("R_A", "R_B", "R_C")}
        R = R_by_key["A"]
        print(f"R from the seed rule: {R_by_key}", flush=True)
    else:
        R = int(args.R)
    opts = runner.Options(R=R, R_by_key=R_by_key, workers=args.workers, out=out, synthetic=args.synthetic,
                          sim_values=QUICK if args.quick else (DRESS if args.dress else ()),
                          plan_q=40 if args.quick else (100 if args.dress else None),
                          eval_q=200 if args.quick else (500 if args.dress else 10_000),
                          plan_dir=Path(args.plan_dir) if args.plan_dir else None)
    awake = keep_awake(True)
    try:
        for layer in layers:
            print(f"== {layer}", flush=True)
            runner.run(design.cells(layer, arms), opts, log=lambda m: print(m, flush=True))
    finally:
        if awake:
            keep_awake(False)


def keep_awake(on: bool) -> bool:
    """Ask Windows not to sleep while a run is going (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); a guard beside the
    power settings. Returns whether the request was made."""
    if sys.platform != "win32":
        return False
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))


if __name__ == "__main__":
    main()
