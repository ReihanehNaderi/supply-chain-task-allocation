"""The pilot's two rules, fixed before the pilot (ADR 0022, decisions 11 and 14; ADR 0021, R3).

- seed_rule: R from the pilot's paired differences. For Layers A and B (and the sensitivity and added runs,
  which use R_A), R is the smallest multiple of 10 with 30 <= R <= 300 at which the projected 95% percentile
  half-width hw * sqrt(R0 / R) of every core paired difference (P8 against P3, P4, P5, P6 and P7, relative to
  J(P6)) is at most 0.5%, under both cost bases, in every arm and scenario of the pilot. For Layer C (and the
  grids and OAT sweeps), the half-width of G at each pilot point is at most 1 percentage point, with R >= 20.
  A rule that 300 cannot meet gives R = 300, flagged. Only R and the flags are written.
- warmup_check: MSER-5 on the calibrated baseline (R3): P6 and P8 per arm, 30 replications of S03 + 2 x S04,
  the replication average of the six daily series; accepted when valid and at most S03 x 20 working days; a
  rejected series is rerun with S04 x 4, then x 8. Only truncation points are written.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import design, stats
from .analysis import BASES, Data, _diff, _J, _ratio, _resampler

CORE_DIFFS = ("P3", "P4", "P5", "P6", "P7")
TARGET_AB, TARGET_C = 0.005, 0.01
FLOOR_AB, FLOOR_C, CAP = 30, 20, 300
WARMUP_SERIES = ("rho", "stock_E1", "stock_E2", "stock_E3", "pipeline", "backorders_E1")


def required_R(hw: float, R0: int, target: float, floor: int, cap: int = CAP) -> tuple:
    """(R, capped): the smallest multiple of 10, at least `floor`, with hw sqrt(R0 / R) <= target."""
    need = R0 * (hw / target) ** 2 if np.isfinite(hw) else float("inf")
    R = max(floor, int(math.ceil(need / 10.0 - 1e-12)) * 10) if np.isfinite(need) else cap + 10
    return (cap, True) if R > cap else (R, False)


def _half(t) -> float:
    lo, hi = stats.percentile(t[1])
    return (hi - lo) / 2.0


def seed_rule(root, arms=design.LLM_ARMS, builder=None, B: int = stats.B_RULE) -> dict:
    data = Data(root, arms, builder, B)        # needs no plans: only the stored replications
    out = {}
    for key, layer in (("R_A", "pilot-A"), ("R_B", "pilot-B")):
        best, capped, R0s, n = FLOOR_AB, False, set(), 0
        for c in data.cells(layer).values():
            for s in [("regime-nosurge" if (x == "regime" and not su) else x) for x, su in c.scenarios]:
                groups = {p: data.group(layer, c.key(), p, s) for p in ("P8", "P6") + CORE_DIFFS}
                if any(g is None for g in groups.values()):
                    continue
                rs = _resampler(groups, B)
                R0s.add(rs.R)
                for basis in BASES:
                    J = {p: _J(rs, g, basis) for p, g in groups.items()}
                    for b in CORE_DIFFS:
                        R, cap = required_R(_half(_ratio(_diff(J["P8"], J[b]), J["P6"])), rs.R, TARGET_AB, FLOOR_AB)
                        best, capped, n = max(best, R), capped or cap, n + 1
        out[key] = dict(R=best, capped=capped, comparisons=n, R0=sorted(R0s))
    best, capped, R0s, n = FLOOR_C, False, set(), 0
    for c in data.cells("pilot-C").values():
        groups = {p: data.group("pilot-C", c.key(), p, "baseline") for p in ("P6", "P8")}
        if any(g is None for g in groups.values()):
            continue
        rs = _resampler(groups, B)
        R0s.add(rs.R)
        for basis in BASES:
            J6, J8 = _J(rs, groups["P6"], basis), _J(rs, groups["P8"], basis)
            R, cap = required_R(_half(_ratio(_diff(J6, J8), J6)), rs.R, TARGET_C, FLOOR_C)
            best, capped, n = max(best, R), capped or cap, n + 1
    out["R_C"] = dict(R=best, capped=capped, comparisons=n, R0=sorted(R0s))
    out["rule"] = "ADR 0022 decision 11: A/B half-width <= 0.5% of J(P6), 30 <= R <= 300; C: G half-width <= 1 pp, R >= 20"
    return out


def write_seed_rule(root, res: dict) -> Path:
    p = Path(root) / "seed-rule.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return p


# ---- the calibrated warm-up check (R3) ----------------------------------------------------------------------------
def _warm(args):
    import sys
    spec, synthetic, modes, values, seed, paths = args
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    builder = None
    if synthetic:
        from exp_helpers import synthetic_builder
        builder = synthetic_builder
    from simulation.config import build_config
    from simulation.covalidate import warmup_series
    inst = design.build(spec, builder=builder)
    out = warmup_series(inst, np.asarray(modes, dtype=int), build_config(values=values), seed)
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def warmup_check(root, arms=design.LLM_ARMS, builder=None, synthetic=False, reps: int = 30, workers: int = 6,
                 values: dict | None = None, log=print, plan_q: int | None = None) -> list:
    """The R3 protocol on the base instance of each arm with its pilot plans of P6 and P8."""
    from simulation.config import build_config
    from simulation.covalidate import mser5
    data = Data(root, arms, builder, plan_q=plan_q)
    root_dir = Path(__file__).resolve().parents[2]
    paths = [str(root_dir / "src"), str(root_dir / "tests")]
    base_cfg = build_config(values=values or {})
    s04 = int(base_cfg["measured_months"])
    limit = int(base_cfg["warmup_months"]) * int(base_cfg["days_per_month"])
    rows = []
    jobs = {}
    for c in data.cells("pilot-A").values():
        pl = data.plans(c)
        for pol in ("P6", "P8"):
            if pl.get(pol, {}).get("modes") is not None:
                jobs[(c.arm, pol)] = (c.spec, pl[pol]["modes"])
    seeds = design.seeds(reps)

    def run(factor, keys):
        vals = dict(values or {})
        vals["measured_months"] = factor * s04
        args = [(jobs[k][0], synthetic, jobs[k][1], vals, s, paths) for k in keys for s in seeds]
        if workers:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(_warm, args))
        else:
            res = [_warm(a) for a in args]
        return {k: res[i * len(seeds):(i + 1) * len(seeds)] for i, k in enumerate(keys)}

    pending = {k: list(WARMUP_SERIES) for k in jobs}
    for factor in (2, 4, 8):
        keys = [k for k, ser in pending.items() if ser]
        if not keys:
            break
        out = run(factor, keys)
        for k in keys:
            still = []
            for sname in pending[k]:
                avg = np.mean([o[sname] for o in out[k]], axis=0)
                m = mser5(avg)
                ok = bool(m["valid"] and m["truncation"] <= limit)
                rows.append(dict(arm=k[0], policy=k[1], series=sname, s04_factor=factor,
                                 truncation_days=int(m["truncation"]), valid=bool(m["valid"]), limit_days=limit,
                                 accepted=ok, first_half_minimiser_days=5 * int(m["d_half"])))
                if not m["valid"]:
                    still.append(sname)
            pending[k] = still
        log(f"warm-up check, S04 x {factor}: {sum(len(v) for v in pending.values())} series still rejected")
    return rows
