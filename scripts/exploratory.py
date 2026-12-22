"""Post hoc, exploratory analyses of Stage 10 (ADR 0023; decided before the research
questions were read). They answer questions that the results raised; none is a test, none enters a verdict, and
none runs a simulation. Every output is labelled exploratory in the results in online supplement S5

- E1, question 1 (H1's slopes lie below 0): from the frozen `points` table only, J(P6), J(P8) and their
  difference J(P6) - J(P8) are regressed on CV(e^AI) and m-bar with H1's covariates (rho_D, beta0, 1/s_pool), with
  the cluster bootstrap over design points that H1 uses (experiments.stats, imported; B = 10,000). It shows which
  side of G = (J(P6) - J(P8)) / J(P6) moves.
- E2, the Layer B losses (P8 loses to P5, P7 and the rule-based policies under misspecification):
  (a) the expected true value of each planning parameter against its nominal value, over all tasks and over the
      tasks that a policy's base plan puts in an AI mode (M2a, M2b, M4). The true parameters are triangular(low,
      base, high) element by element (simulation.perturb), so the expectation is (low + mode + high) / 3 in closed
      form; the script checks it against the draws of the stored Layer B seeds (perturb.true_instance);
  (b) the modes of every Layer A policy's base plan, per arm, from the plan cache.

Usage (from the project root):
    python scripts/exploratory.py results/stage9 [--out <dir>] [--check-seeds 300]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import reporting, stats  # noqa: E402

VARIANT = {"C": "main", "robust-v1-C": "v1", "robust-gamma-C": "gamma"}
BASES = ("base", "L")
OUTCOMES = ("J_P6", "J_P8", "J_P6 - J_P8")
REGRESSORS = ("cv", "mbar")
PARAMS = ("eAI", "eA", "eH", "A", "L", "V")
AI_MODES = ("M2a", "M2b", "M4")


# ---- E1 ------------------------------------------------------------------------------------------------------------
def e1(points: list, B: int = stats.B_REPORT) -> list:
    out = []
    num = reporting.num
    for layer, variant in VARIANT.items():
        for arm in sorted({r["arm"] for r in points if r["layer"] == layer}):
            rows = [r for r in points if r["layer"] == layer and r["arm"] == arm
                    and str(r.get("infeasible")) not in ("True", "true", "1")]
            if len(rows) < 8:
                continue
            X = np.array([[num(r["cv"]), num(r["mbar"]), num(r["rho"]), num(r["beta0"]), 1.0 / num(r["s_pool"])]
                          for r in rows])
            for basis in BASES:
                j6 = np.array([num(r[f"J_P6_{basis}"]) for r in rows])
                j8 = np.array([num(r[f"J_P8_{basis}"]) for r in rows])
                ys = (j6, j8, j6 - j8)

                def stat(ix, ys=ys, X=X):
                    return np.concatenate([stats.ols(X[ix], y[ix])[1:3] for y in ys])
                est, boot, jack = stats.cluster_boot(len(rows), stat, B=B)
                for k, outcome in enumerate(OUTCOMES):
                    for m, reg in enumerate(REGRESSORS):
                        s = stats.summarise_coef(est, boot, jack, 2 * k + m, "+")
                        out.append(dict(variant=variant, arm=arm, basis=basis, outcome=outcome, regressor=reg,
                                        points=len(rows), mean_J_P6=float(j6.mean()), estimate=s["estimate"],
                                        lo=s["lo"], hi=s["hi"]))
    return out


# ---- E2 ------------------------------------------------------------------------------------------------------------
def expected_triangular(lo, mode, hi) -> np.ndarray:
    """The mean of simulation.perturb.triangular: bounds sorted, mode clipped into them, (a + b + c) / 3."""
    lo, mode, hi = (np.asarray(x, dtype=float) for x in (lo, mode, hi))
    a, b = np.minimum(np.minimum(lo, mode), hi), np.maximum(np.maximum(lo, mode), hi)
    return (a + b + np.clip(mode, a, b)) / 3.0


def base_plans(root: Path, arms) -> dict:
    """{arm: {policy: modes (names)}} of the Layer A base plans, from the plan cache."""
    from allocation import MODES
    from experiments import analysis
    data = analysis.Data(root, tuple(arms), None, stats.B_REPORT, None)
    out = {}
    for cell in data.cells("A").values():
        plans = data.plans(cell)
        out[cell.arm] = {p: [MODES[int(m)] for m in v["modes"]] for p, v in plans.items()
                         if isinstance(v, dict) and v.get("modes") is not None}
    return out


def e2(root: Path, arms, check_seeds: int = 300) -> tuple:
    from allocation.data import build_instance
    from experiments.store import Store
    from simulation import perturb
    plans = base_plans(root, arms)
    rows_plans, rows_truth = [], []
    first_seed = {}
    for r in Store(root).rows("B"):
        first_seed.setdefault(r["arm"], int(r["seed_first"]))
    for arm in arms:
        base = build_instance(arm)
        lo, hi = build_instance(arm, levels={"*": "low"}), build_instance(arm, levels={"*": "high"})
        for policy, modes in sorted(plans.get(arm, {}).items()):
            c = Counter(modes)
            rows_plans.append(dict(arm=arm, policy=policy, tasks=len(modes), **{m: c.get(m, 0) for m in
                                                                               ("M0", "M1", "M2a", "M2b", "M3", "M4")}))
        draws = {p: [] for p in PARAMS}
        s0 = first_seed.get(arm)
        if s0 is not None and check_seeds:
            for seed in range(s0, s0 + check_seeds):
                _, d = perturb.true_instance(arm, seed)
                for p in PARAMS:
                    draws[p].append(np.asarray(d[p], dtype=float))
        sets = {"all tasks": np.ones(base.n, dtype=bool)}
        for policy in ("P8", "P7", "P6", "P5"):
            modes = plans.get(arm, {}).get(policy)
            if modes is not None:
                sets[f"AI modes of {policy}"] = np.array([m in AI_MODES for m in modes])
        for p in PARAMS:
            nominal = np.asarray(getattr(base, p), dtype=float)
            expect = expected_triangular(getattr(lo, p), nominal, getattr(hi, p))
            mc = np.mean(draws[p], axis=0) if draws[p] else None
            for name, sel in sets.items():
                nom_s, exp_s = float(nominal[sel].sum()), float(expect[sel].sum())
                rows_truth.append(dict(arm=arm, parameter=p, tasks=name, n=int(sel.sum()), nominal_sum=nom_s,
                                       expected_true_sum=exp_s, ratio=exp_s / nom_s if nom_s > 0 else float("nan"),
                                       seeds_checked=len(draws[p]),
                                       mc_true_sum=float(mc[sel].sum()) if mc is not None else float("nan")))
    return rows_plans, rows_truth


# ---- the run -------------------------------------------------------------------------------------------------------
def run(root: Path, out: Path, arms=("opus", "gemini", "luna"), B: int = stats.B_REPORT, check_seeds: int = 300,
        log=print) -> dict:
    root, out = Path(root), Path(out)
    points = reporting.read(reporting.verified(root / "analysis")["points"])     # fixed before reading
    res = {"e1_h1_sides": e1(points, B)}
    res["e2_plans"], res["e2_truth"] = e2(root, arms, check_seeds)
    for name, rows in res.items():
        reporting.write_csv(out / f"{name}.csv", rows)
        log(f"{name}: {len(rows)} rows")
    reporting.write_manifest(out)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-seeds", type=int, default=300)
    args = ap.parse_args()
    root = Path(args.store)
    out = Path(args.out) if args.out else root / "analysis-exploratory"
    run(root, out, check_seeds=args.check_seeds)
    print(f"wrote 3 exploratory tables and the manifest to {out}")


if __name__ == "__main__":
    main()
