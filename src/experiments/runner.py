"""The Stage 9 runner (ADR 0022, Consequences; decisions 2, 11, 12 and 13).

Two phases per call:
1. plans: every (instance, q, seed, planning options) the cells need, with the missing policies only (the
   plan cache is reused across layers and on resume), and the oracle (P8 on each replication's true
   instance, Layer B);
2. simulation: one job per (group, seed); the records of a group are written when all R seeds are back.

Jobs run on a process pool (`workers` > 0) or in this process (`workers` = 0, for tests). Each job is fully
determined by its inputs, so the results do not depend on the worker count or the order of completion.
Failures are classified and counted (decision 12): a planning failure stops its groups before simulation;
an exception in a simulation is `simulation_error`; a crashed worker gets one retry with the same seed, and a
second crash is `worker_crash`. Nothing is ever replaced by another plan or seed.

Blinding (decision 13): the log reports counts, status, validity, timing and hashes only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import design
from .design import Cell, InstanceSpec, seeds
from .levers import combine_modes
from .plans import ORACLE, PlanCache, make_plans, versions
from .store import Store, scenario_tag
from .summary import stack, summarise

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "stage9"


@dataclass
class Options:
    R: int
    workers: int = 6
    out: Path = OUT
    synthetic: bool = False
    sim_values: tuple = ()            # extra simulator values for every cell (quick runs: short horizons)
    check_every: int = 20             # the sampled inventory-identity check (decision 12)
    eval_J: bool = True
    plan_q: int | None = None         # override of every cell's planning q (smoke runs only)
    eval_q: int = 10_000
    max_inflight: int = 0             # 0: 4 x workers
    log_every: float = 60.0
    plan_dir: Path | None = None      # the plan cache (default <out>/raw/plans); plans depend only on the
                                      # instance, q, the seed and the planning options, so stores may share one
    R_by_key: dict | None = None      # R per replication key {"A": .., "B": .., "C": ..} (the seed rule); a
                                      # cell takes the R of its key, or R when its key is not given


# ---- both sides ------------------------------------------------------------------------------------------
_MODE = {"synthetic": False}
_INST: dict = {}


def _init(paths, synthetic):
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    _MODE["synthetic"] = synthetic


def _builder():
    if _MODE["synthetic"]:
        from exp_helpers import synthetic_builder
        return synthetic_builder
    return None


def _remember(key, make):
    inst = _INST.get(key)
    if inst is None:
        if len(_INST) > 96:
            _INST.clear()
        inst = _INST[key] = make()
    return inst


def build_cached(spec: InstanceSpec):
    return _remember((_MODE["synthetic"], spec.key()), lambda: design.build(spec, builder=_builder()))


def truth_instance(spec: InstanceSpec, seed: int, dependence: str):
    """The replication's true instance (Layer B; ADR 0021 decision 12, R2)."""
    def make():
        if _MODE["synthetic"]:
            from exp_helpers import synthetic_truth
            return synthetic_truth(spec, seed, dependence)
        from simulation.perturb import true_instance
        return true_instance(spec.arm, seed, reviewer=spec.reviewer, family=spec.family, jev=spec.jev,
                             regime=dict(spec.regime) if spec.regime is not None else None,
                             values=dict(spec.values) or None, dependence=dependence)[0]
    return _remember((_MODE["synthetic"], "truth", spec.key(), seed, dependence), make)


# ---- worker side ---------------------------------------------------------------------------------------
def _work(job):
    jid, kind, payload = job
    try:
        if kind == "plan":
            spec, q, seed, plan_kw, policies, eval_J, eval_q = payload
            inst = build_cached(spec)
            return dict(instance_hash=inst.hash(),
                        recs=make_plans(inst, policies, q=q, seed=seed, plan_kw=dict(plan_kw), eval_J=eval_J,
                                        eval_q=eval_q))
        if kind == "oracle":
            spec, rseed, dependence, q, seed, eval_J, eval_q = payload
            inst = truth_instance(spec, rseed, dependence)
            return dict(instance_hash=inst.hash(),
                        recs=make_plans(inst, ("P8",), q=q, seed=seed, eval_J=eval_J, eval_q=eval_q))
        if kind == "sim":
            return _sim(payload)
        raise ValueError(f"unknown job kind {kind!r}")
    except Exception as exc:                                   # classified, never retried (decision 12)
        return dict(error=f"{type(exc).__name__}: {exc}"[:500])


def _sim(payload):
    from simulation.config import build_config
    from simulation.run import simulate
    from simulation.scenarios import Scenario
    spec, truth, sim, scen, surge, rseed, modes, pools, sim_values, check_every = payload
    inst = build_cached(spec) if truth[0] == "nominal" else truth_instance(spec, rseed, truth[1])
    sv = dict(sim.values)
    sv.update(dict(sim_values))
    cfg = build_config(levels=dict(sim.levels), values=sv, **dict(sim.switches))
    months = int(round(cfg["warmup_months"] + cfg["measured_months"]))
    t0 = time.perf_counter()
    res = simulate(inst, np.asarray(modes, dtype=int), cfg, Scenario(scen, surge=surge), seed=rseed, pools=pools,
                   months=months, check_every=check_every)
    return dict(rec=summarise(res), seconds=time.perf_counter() - t0, sim_instance=inst.hash())


# ---- main side ---------------------------------------------------------------------------------------
def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:            # pragma: no cover
        return ""


def _execute(jobs: list, opts: Options, on_result, log) -> Counter:
    """Run jobs; on_result(job, result) in the main process. One retry for a crashed worker."""
    counts = Counter()
    paths = [str(ROOT / "src"), str(ROOT / "tests")]
    if opts.workers == 0:
        _init(paths, opts.synthetic)
        for j in jobs:
            on_result(j, _work(j))
            counts["done"] += 1
        return counts
    cap = opts.max_inflight or 4 * opts.workers
    pending = deque(jobs)
    attempts: Counter = Counter()
    while pending:
        inflight: dict = {}
        try:
            with ProcessPoolExecutor(max_workers=opts.workers, initializer=_init,
                                     initargs=(paths, opts.synthetic)) as ex:
                while pending or inflight:
                    while pending and len(inflight) < cap:
                        j = pending.popleft()
                        inflight[ex.submit(_work, j)] = j
                    finished, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
                    for f in finished:
                        r = f.result()                 # raises BrokenProcessPool if a worker died
                        on_result(inflight.pop(f), r)
                        counts["done"] += 1
        except BrokenProcessPool:
            lost = []
            for f, j in inflight.items():
                if f.done() and f.exception() is None:
                    on_result(j, f.result())
                    counts["done"] += 1
                else:
                    lost.append(j)
            for j in lost:
                attempts[j[0]] += 1
                if attempts[j[0]] <= 1:
                    pending.appendleft(j)
                    counts["retried"] += 1
                else:
                    on_result(j, dict(error="worker_crash"))
                    counts["crashed"] += 1
            log(f"a worker crashed: {len(lost)} jobs back in the queue (one retry each)")
    return counts


def check_options(opts: Options) -> None:
    """A store holds runs of one set of options: the simulator values, the planning q and the stand-in flag are
    not part of a group's key, so a resumed run with other options would mix them silently. The first run
    writes run-options.json; a later run with different options is refused."""
    meta = dict(synthetic=bool(opts.synthetic), sim_values=[list(x) for x in opts.sim_values], plan_q=opts.plan_q,
                eval_q=int(opts.eval_q), eval_J=bool(opts.eval_J), check_every=int(opts.check_every))
    p = Path(opts.out) / "run-options.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old != meta:
            raise ValueError(f"{p} holds runs with other options ({old}); use another --out directory")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def run(cells: list[Cell], opts: Options, log=print) -> dict:
    """Plan and simulate the cells. Returns counts only."""
    t_start = time.perf_counter()
    check_options(opts)
    store = Store(opts.out)
    cache = PlanCache(Path(opts.plan_dir) if opts.plan_dir else opts.out / "raw" / "plans")
    _init([str(ROOT / "src"), str(ROOT / "tests")], opts.synthetic)
    builder = _builder()
    commit, ver = _commit(), versions()
    q_of = lambda c: opts.plan_q or c.plan_q                         # noqa: E731
    R_of = lambda c: int((opts.R_by_key or {}).get(c.rkey, opts.R))  # noqa: E731
    hashes: dict = {}

    def ihash(spec):
        if spec.key() not in hashes:
            hashes[spec.key()] = design.build(spec, builder=builder).hash()
        return hashes[spec.key()]

    def full_of(c):
        return c.spec.with_(levers=tuple(lv for lv in c.spec.levers if lv[0] != "subset"))

    # ---- phase 1: plans and oracles (missing ones only)
    need: dict = defaultdict(set)
    for c in cells:
        need[(c.spec, q_of(c), c.plan_seed, c.plan_kw)].update(p for p in c.policies if p != ORACLE)
        if c.extra and c.extra[0] == "single_firm":
            need[(full_of(c), q_of(c), c.plan_seed, c.plan_kw)].add("P5")
    jobs = []
    for (spec, q, s, kw), pols in need.items():
        have = cache.load(ihash(spec), q, s, dict(kw))
        missing = tuple(sorted(p for p in pols if p not in have))
        if missing:
            jobs.append((("plan", len(jobs)), "plan", (spec, q, s, kw, missing, opts.eval_J, opts.eval_q)))
    oracle_hash: dict = {}
    for c in cells:
        if ORACLE not in c.policies or c.truth[0] != "perturb":
            continue
        for rs in seeds(R_of(c)):
            key = (c.spec.key(), rs, c.truth[1])
            if key in oracle_hash:
                continue
            h = truth_instance(c.spec, rs, c.truth[1]).hash()
            oracle_hash[key] = h
            if "P8" not in cache.load(h, q_of(c), c.plan_seed, {}):
                jobs.append((("oracle",) + key, "oracle",
                             (c.spec, rs, c.truth[1], q_of(c), c.plan_seed, opts.eval_J, opts.eval_q)))
    plan_fail = Counter()

    def on_plan(job, r):
        if "error" in r:
            plan_fail["planning_error"] += 1
            log(f"planning job failed: {r['error'][:160]}")
            return
        p = job[2]
        q, s, kw = (p[1], p[2], dict(p[3])) if job[1] == "plan" else (p[3], p[4], {})
        cache.save(r["instance_hash"], q, s, kw, r["recs"])
        for rec in r["recs"].values():
            if rec.get("failure"):
                plan_fail[rec["failure"]] += 1

    t0 = time.perf_counter()
    if jobs:
        log(f"phase 1: {len(jobs)} planning jobs on {opts.workers or 'no'} workers")
        _execute(jobs, opts, on_plan, log)
    t_plan = time.perf_counter() - t0

    def plans_of(spec, q, s, kw):
        return cache.load(ihash(spec), q, s, dict(kw))

    # ---- plan-level cells: one row per (cell, policy); the plans are the result (stored, never printed)
    for c in cells:
        if not c.plan_level:
            continue
        pl = plans_of(c.spec, q_of(c), c.plan_seed, c.plan_kw)
        for pol in c.policies:
            if (c.key(), pol, "") in store.done(c.layer):
                continue
            rec = pl.get(pol)
            fail = "missing" if rec is None else (rec.get("failure") or "")
            rec = rec or {}
            store.add_row(c.layer, dict(layer=c.layer, label=c.label, cell=c.key(), arm=c.arm, policy=pol, scenario="",
                                        status="failed" if fail else "done", failure=fail, error=rec.get("error", ""),
                                        plan_instance=ihash(c.spec), plan_hash=rec.get("plan_hash", ""),
                                        plan_status=rec.get("status", ""), plan_gap=rec.get("gap", ""),
                                        planned_load=rec.get("planned_load", ""),
                                        over_capacity=rec.get("over_capacity", ""), seconds_plan=rec.get("seconds", ""),
                                        commit=commit, **ver))

    # ---- phase 2: simulation (each cell at the R of its key)
    groups: dict = {}
    sim_jobs = []
    for c in (c for c in cells if not c.plan_level):
        sd = seeds(R_of(c))
        pl = plans_of(c.spec, q_of(c), c.plan_seed, c.plan_kw)
        pools, combine, sim_spec = None, None, c.spec
        if c.extra and c.extra[0] == "single_firm":
            ids = list(c.extra[1])
            sim_spec = full_of(c)
            full_ids = design.build(sim_spec, builder=builder).task_ids
            p5 = plans_of(sim_spec, q_of(c), c.plan_seed, c.plan_kw).get("P5", {})
            pools = [[t for t in full_ids if t not in ids], ids]
            combine = (p5.get("modes"), full_ids, ids)
        for pol in c.policies:
            for scen, surge in c.scenarios:
                tag = scenario_tag(scen, surge)
                gk = (c.key(), pol, tag)
                if gk in store.done(c.layer):
                    continue
                rec = pl.get(pol, {}) if pol != ORACLE else {}
                row = dict(layer=c.layer, label=c.label, cell=c.key(), arm=c.arm, policy=pol, scenario=tag, surge=surge,
                           R=len(sd), seed_first=sd[0], seed_last=sd[-1], plan_instance=ihash(c.spec),
                           plan_hash=rec.get("plan_hash", ""), plan_status=rec.get("status", ""),
                           plan_gap=rec.get("gap", ""), planned_load=rec.get("planned_load", ""),
                           over_capacity=rec.get("over_capacity", ""), config=c.sim.key(),
                           seconds_plan=rec.get("seconds", ""), commit=commit, **ver)
                if pol != ORACLE and (not rec or rec.get("failure")):
                    store.add_row(c.layer, dict(row, status="failed", failure=rec.get("failure", "missing"),
                                                error=rec.get("error", "")))
                    continue
                g = groups[gk] = dict(cell=c, scen=(scen, surge), row=row, recs={}, errors=[], seconds=0.0, sims=set(),
                                      sd=sd)
                for i, rs in enumerate(sd):
                    if pol == ORACLE:
                        orec = cache.load(oracle_hash[(c.spec.key(), rs, c.truth[1])], q_of(c), c.plan_seed,
                                          {}).get("P8", {})
                        if not orec or orec.get("failure"):
                            g["errors"].append(f"oracle seed {rs}: {orec.get('failure', 'missing')}")
                            g["recs"][i] = None
                            continue
                        modes = orec["modes"]
                    else:
                        modes = rec["modes"]
                    if combine is not None:
                        if combine[0] is None:
                            g["errors"].append("single firm: the full instance's P5 plan is missing")
                            g["recs"][i] = None
                            continue
                        modes = combine_modes(combine[0], modes, combine[1], combine[2]).tolist()
                    sim_jobs.append((("sim", gk, i), "sim", (sim_spec, c.truth, c.sim, scen, surge, rs, modes, pools,
                                                             opts.sim_values, opts.check_every)))
    for gk in [k for k, g in groups.items() if len(g["recs"]) == len(g["sd"])]:
        _finish(store, gk, groups.pop(gk))

    total = len(sim_jobs)
    progress = dict(t=time.perf_counter(), n=0)

    def on_sim(job, r):
        _, gk, i = job[0]
        g = groups[gk]
        if "error" in r:
            g["errors"].append(r["error"])
            g["recs"][i] = None
        else:
            g["recs"][i] = r["rec"]
            g["seconds"] += r["seconds"]
            g["sims"].add(r["sim_instance"])
        if len(g["recs"]) == len(g["sd"]):
            _finish(store, gk, groups.pop(gk))
        progress["n"] += 1
        if time.perf_counter() - progress["t"] > opts.log_every:
            progress["t"] = time.perf_counter()
            log(f"simulation {progress['n']}/{total} replications; {(time.perf_counter() - t_start) / 60:.1f} min")

    t1 = time.perf_counter()
    counts = Counter()
    if sim_jobs:
        log(f"phase 2: {total} replications in {len(groups)} groups on {opts.workers or 'no'} workers")
        counts = _execute(sim_jobs, opts, on_sim, log)
    out = dict(cells=len(cells), plan_jobs=len(jobs), planning_failures=dict(plan_fail), replications=total,
               seconds_plan=round(t_plan, 1), seconds_sim=round(time.perf_counter() - t1, 1),
               retried=counts.get("retried", 0), crashed=counts.get("crashed", 0))
    log(f"done: {out}")
    return out


def _finish(store: Store, gk, g):
    c: Cell = g["cell"]
    sd = g["sd"]
    row = dict(g["row"])
    recs = [g["recs"][i] for i in range(len(sd))]
    row["seconds_sim"] = round(g["seconds"], 2)
    row["sim_instance"] = next(iter(g["sims"])) if len(g["sims"]) == 1 else ("per-seed" if g["sims"] else "")
    if g["errors"] or any(r is None for r in recs):
        crash = any(e == "worker_crash" for e in g["errors"])
        row.update(status="failed", failure="worker_crash" if crash else "simulation_error",
                   error=" | ".join(g["errors"])[:500])
        store.add_row(c.layer, row)
        return
    arrays = stack(recs)
    arrays["seeds"] = np.asarray(sd, dtype=np.int64)
    invalid = int((~arrays["valid"]).sum())
    scen, surge = g["scen"]
    path = store.group_path(c.layer, gk[0], gk[1], scen, surge)
    digest = store.write_group(path, arrays)
    row.update(status="done", failure="nonfinite" if invalid else "", invalid_reps=invalid,
               file=path.relative_to(store.root).as_posix(), sha256=digest)
    store.add_row(c.layer, row)
