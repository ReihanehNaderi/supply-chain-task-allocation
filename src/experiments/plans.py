"""Plans of a cell's instance, with their failure class, provenance and the MILP-evaluated J (ADR 0022,
decisions 2 and 12). Plans are cached on disk by instance hash, so that every layer that plans the same
instance (Layer A, the base-plan sensitivity cases, the S rows) reuses one plan.

Stored, never printed: modes and objectives are results (ADR 0020, decision 9; ADR 0022, decision 13).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from allocation.evaluate import evaluate, state_loads
from allocation.milp import highs_version
from allocation.policies import policy_plan
from allocation.scenarios import evaluation, planning

ORACLE = "oracle"


def versions() -> dict:
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, highs=highs_version())


def plan_hash(modes) -> str:
    return hashlib.sha256(np.asarray(modes, dtype=np.int64).tobytes()).hexdigest()[:16]


def classify(name: str, out: dict) -> str | None:
    """The failure class of a plan (decision 12), or None if it is valid."""
    if out.get("modes") is None:
        return "infeasible"
    status = out.get("status")
    if status is not None and status != 0:
        return "time_limit" if status == 1 else ("infeasible" if status == 2 else f"solver_status_{status}")
    if name == "P6" and not out.get("converged", True):
        return "p6_not_converged"
    return None


def make_plans(inst, policies, q: int = 1000, seed: int = 1, plan_kw: dict | None = None, eval_J: bool = True,
               eval_q: int = 10_000, eval_seed: int = 2, gap: float = 1e-6) -> dict:
    """{policy: record} for the instance. A record holds the modes, status, gap, time, P6's convergence,
    the over-capacity flag, the failure class, the hashes, the versions and the MILP-evaluated J."""
    plan_kw = dict(plan_kw or {})
    sset = planning(inst, q=q, seed=seed, **plan_kw)
    ev_set = evaluation(inst, q=eval_q, seed=eval_seed, **plan_kw) if eval_J else None
    out = {}
    for name in policies:
        t0 = time.perf_counter()
        try:
            res = policy_plan(name, inst, sset, q, seed, gap=gap, plan_kw=plan_kw)
        except Exception as exc:                       # a planning error is a counted failure, never retried
            out[name] = dict(policy=name, failure="planning_error", error=repr(exc)[:500], modes=None,
                             instance_hash=inst.hash(), seconds=time.perf_counter() - t0, **versions())
            continue
        rec = record(name, inst, sset, res, time.perf_counter() - t0, ev_set)
        rec.update(q=q, seed=seed, plan_kw=plan_kw)
        out[name] = rec
    return out


def record(name: str, inst, sset, res: dict, seconds: float, ev_set=None) -> dict:
    modes = res.get("modes")
    rec = dict(policy=name, failure=classify(name, res), status=res.get("status"), gap=res.get("gap"),
               seconds=seconds, converged=res.get("converged"), sweeps=res.get("sweeps"),
               instance_hash=inst.hash(), **versions())
    if modes is not None:
        modes = np.asarray(modes, dtype=int)
        rho = state_loads(inst, sset, modes)
        rec.update(modes=modes.tolist(), plan_hash=plan_hash(modes), planned_load=float(rho[0]),
                   over_capacity=bool(rho[0] > inst.rho_max + 1e-9), objective=res.get("objective"))
        if ev_set is not None:
            e = evaluate(inst, ev_set, modes)
            rec["milp_J"] = dict(objective=float(e["objective"]), fixed=float(e["fixed"]),
                                 expected=float(e["expected"]), cvar=float(e["cvar"]))
    else:
        rec.update(modes=None, plan_hash=None, over_capacity=None)
    return rec


class PlanCache:
    """Plans on disk: one JSON file per (instance hash, q, seed, planning options), {policy: record}."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, inst_hash: str, q: int, seed: int, plan_kw: dict | None) -> Path:
        kw = hashlib.sha256(json.dumps(plan_kw or {}, sort_keys=True).encode()).hexdigest()[:8]
        return self.root / f"{inst_hash[:24]}-q{q}-s{seed}-{kw}.json"

    def load(self, inst_hash: str, q: int, seed: int, plan_kw: dict | None) -> dict:
        p = self.path(inst_hash, q, seed, plan_kw)
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))

    def save(self, inst_hash: str, q: int, seed: int, plan_kw: dict | None, recs: dict) -> None:
        p = self.path(inst_hash, q, seed, plan_kw)
        p.parent.mkdir(parents=True, exist_ok=True)
        cur = self.load(inst_hash, q, seed, plan_kw)
        cur.update(recs)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, sort_keys=True, default=float), encoding="utf-8")
        os.replace(tmp, p)
