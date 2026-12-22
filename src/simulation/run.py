"""One replication: the chain, the case layer, the pool, the gates and the events, day by day
(the simulator specification in online supplement S4; ADR 0021, decisions 2-14).

One case layer and one set of pools drive several chains in lockstep (ADR 0021, point 1).
The chains never feed back into the cases or the pools, so each chain is exactly the run it would be on its
own. The default chains are the policy run ("all": every error kept) and the paired error-free run
("none"); the loss of a month is Lambda_n = C_n(all) - C_n(none) (decision 10).

The order of a day (section 2):
  1. shipments due today arrive and enter their receipt gates;
  2-3. cases arrive; automated parts are done; pool work joins the queue;
  4. each pool works through its queue (regular hours, then overtime for work older than S18 days);
  5. cases done today take effect: errors become events, induced errors are sent along injected links,
     the gates' completion counters advance;
  6. gated flow items release what their gates allow;
  7. end-customer demand is served at E1;
  8. on the last day of a week: the forecast is updated and E1, E2, E3 order in turn;
  9. the day's costs are booked.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from allocation.core import hardness, reviewer_r_o

from . import rng as rngmod
from .cases import CaseLayer
from .config import SimConfig
from .demand import demand_path
from .events import DOC_TASK, EventEngine, Variant, apply, origin_weights, unit_costs_L
from .factors import Factors
from .gates import GateBank, gating_tasks
from .inventory import BUFFER_DAYS, ECHELONS, Chain, e4_lead_table
from .pool import Pool
from .scenarios import Calendar, Scenario

POLICY = Variant("all", keep="all")
ERROR_FREE = Variant("none", keep="none")
DEFAULT_VARIANTS = (POLICY, ERROR_FREE)
STATS = ("arrivals", "pool_cases", "pool_hours", "err_now", "err_done", "escalated", "covered", "agent_done",
         "ai_wrong", "m3_wrong", "m3_caught", "m3_correct", "m3_overridden", "opcost")


@dataclass
class ChainRecord:
    """Monthly costs and weekly flows of one chain."""
    variant: Variant
    holding: np.ndarray            # (M) holding on usable stock
    pipeline: np.ndarray           # (M) holding on goods in transit and receipts held at gates
    backorder_e1: np.ndarray
    backorder_internal: np.ndarray
    lost_cost: np.ndarray
    event_cost: np.ndarray         # (M) direct event costs
    event_cost_task: np.ndarray    # (M, n)
    event_count_task: np.ndarray   # (M, n) effective errors kept
    event_staked_task: np.ndarray  # (M, n) errors kept, weighted by the day's stakes (any cost basis, R1)
    event_cost_origin: np.ndarray  # (M, n + 1), the last column E4
    orders: np.ndarray             # (W, 3, F) orders placed at the review
    received: np.ndarray           # (W, 3, F) orders released to k by the gate of k - 1 (E1: unused)
    served: np.ndarray             # (W, F) served on the day of demand
    lost: np.ndarray               # (W, F)
    trunc: np.ndarray              # (W, 3, F) truncation bound at the review
    chain: Chain | None = None


@dataclass
class RunResult:
    meta: dict
    months: int
    warmup: int
    measured: np.ndarray           # (M) bool
    episode_month: np.ndarray      # (M) bool
    demand: np.ndarray             # (W, F) end-customer demand
    fixed: np.ndarray              # (M) sum of F_im
    opcost: np.ndarray             # (M)
    wages_regular: np.ndarray      # (M)
    wages_overtime: np.ndarray     # (M)
    delay_cost: np.ndarray         # (M)
    hours_regular: np.ndarray      # (M)
    hours_overtime: np.ndarray     # (M)
    stats: dict                    # name -> (M, n) monthly counts
    pools: list                    # per pool: dict of daily series and delay histograms
    pool_of_task: np.ndarray       # (n)
    chains: dict                   # variant name -> ChainRecord
    trace: list | None = None
    layer: CaseLayer | None = field(default=None, repr=False)
    unit_L: np.ndarray | None = None   # (n) every task's own error at L_i: the L basis (ADR 0021)

    def shared_cost(self) -> np.ndarray:
        """Costs every chain of the run shares: fixed, operating, wages and delay costs."""
        return self.fixed + self.opcost + self.wages_regular + self.wages_overtime + self.delay_cost

    def event_cost(self, variant: str = "all", basis: str = "base") -> np.ndarray:
        """Monthly direct event cost of a chain under a cost basis (ADR 0021).

        "base": the configuration's own prices (S37 for the internal decisions, L_i for the others; L_i for
        every task under `physical_at_L`). "L": every task's own error at L_i, the physical effects unchanged.
        """
        r = self.chains[variant]
        if basis == "base":
            return r.event_cost
        if basis == "L":
            if self.unit_L is None:
                raise ValueError("this run carries no L-basis prices")
            return r.event_staked_task @ self.unit_L
        raise ValueError(f"unknown cost basis {basis!r}")

    def total(self, variant: str = "all", basis: str = "base") -> np.ndarray:
        """Monthly total cost C_n of a chain (decision 10) under a cost basis (R1)."""
        r = self.chains[variant]
        return (self.shared_cost() + self.event_cost(variant, basis) + r.holding + r.pipeline + r.backorder_e1
                + r.backorder_internal + r.lost_cost)


def _pool_partition(inst, pools) -> list:
    if pools is None:
        return [list(range(inst.n))]
    pos = {t: i for i, t in enumerate(inst.task_ids)}
    out = [[pos[t] for t in group] for group in pools]
    flat = sorted(i for g in out for i in g)
    if flat != list(range(inst.n)):
        raise ValueError("pools must partition the tasks")
    return out


def simulate(inst, modes, cfg: SimConfig, scenario: Scenario | None = None, seed: int = 0,
             variants=DEFAULT_VARIANTS, pools=None, months: int | None = None, trace: bool = False,
             check_every: int = 0, check_feasible: bool = True, inject: dict | None = None,
             keep_chains: bool = False, observer=None) -> RunResult:
    """Simulate one replication of a plan (one mode per task) under a scenario.

    variants: the chains of the run (`events.Variant`). pools: None (one shared pool) or a partition of the
    task ids into pools. months: the horizon (default S03 + S04). inject: {day: [(task id, family, count)]}
    extra own errors, for the traces of V12. observer: None or a function (day, {name: chain}, layer, engine)
    called at the end of every day (traces). A run is fully determined by (instance, plan, scenario, seed).
    """
    scenario = scenario or Scenario()
    variants = tuple(variants)
    names = [v.name for v in variants]
    if len(set(names)) != len(names):
        raise ValueError("variant names must differ")
    cal = Calendar(inst, cfg, scenario, seed, months)
    dpm, wd, M, W_, days = cal.dpm, cal.wd, cal.months, cal.weeks, cal.days
    F, n, mu = int(cfg["families"]), inst.n, float(cfg["mu_week"])
    modes = np.asarray(modes, dtype=int)

    D = demand_path(rngmod.stream(seed, "demand"), W_, F, mu, cfg["ar1_rho"], cfg["demand_cv"],
                    shock=cal.demand_mult)
    doc = DOC_TASK if (DOC_TASK in inst.task_ids and cfg["e4_document_error"] > 0) else None
    layer = CaseLayer(inst, modes, cfg, seed, gating=gating_tasks(), check_feasible=check_feasible, doc_task=doc)
    groups = _pool_partition(inst, pools)
    pool_of = np.zeros(n, dtype=int)
    pool_list = []
    for p, g in enumerate(groups):
        pool_of[g] = p
        H = float(inst.s_pool * np.sum(inst.V[g] * inst.h0[g]))
        pool_list.append(Pool(cfg, inst.rv, H, n))
    pool_of_l = pool_of.tolist()
    factors = Factors(inst, cfg, rngmod.stream(seed, "factors"))
    engine = EventEngine(inst, cfg, modes, seed, trace=trace)
    if inject:
        pos = {t: i for i, t in enumerate(inst.task_ids)}
        for day, items in inject.items():
            engine.inject[int(day)] = [(pos[t], int(f), int(c)) for t, f, c in items]
    table = e4_lead_table(cfg, days + BUFFER_DAYS, rngmod.stream(seed, "e4_lead"))
    physical = not cfg.physical_at_L
    manual_load = bool(cfg.manual_load)
    m_task = hardness(inst.rv, n).tolist()

    chains, weights, expiries, recs = [], [], [], []
    for v in variants:
        ch = Chain(cfg, days, gates=GateBank(inst.task_ids, layer), e4_table=table)
        ch.initialise()
        chains.append(ch)
        weights.append(origin_weights(v, inst.task_ids))
        expiries.append({})
        recs.append(ChainRecord(
            variant=v, holding=np.zeros(M), pipeline=np.zeros(M), backorder_e1=np.zeros(M),
            backorder_internal=np.zeros(M),
            lost_cost=np.zeros(M), event_cost=np.zeros(M), event_cost_task=np.zeros((M, n)),
            event_count_task=np.zeros((M, n)), event_staked_task=np.zeros((M, n)),
            event_cost_origin=np.zeros((M, n + 1)),
            orders=np.zeros((W_, ECHELONS, F)), received=np.zeros((W_, ECHELONS, F)), served=np.zeros((W_, F)),
            lost=np.zeros((W_, F)), trunc=np.zeros((W_, ECHELONS, F), dtype=bool)))
    prev_recv = [ch.received_cum.copy() for ch in chains]
    prev_trunc = [ch.trunc_binds.copy() for ch in chains]

    fixed_month = float(inst.F[np.arange(n), modes].sum())
    w, prem = float(inst.w), float(cfg["overtime_premium"])
    s20 = float(cfg["delay_cost_share"])
    delay_unit = s20 * inst.L.astype(float) * ~layer.gating if s20 > 0 else None
    out = dict(fixed=np.full(M, fixed_month), opcost=np.zeros(M), wages_regular=np.zeros(M),
               wages_overtime=np.zeros(M), delay_cost=np.zeros(M), hours_regular=np.zeros(M),
               hours_overtime=np.zeros(M))
    stats = {k: np.zeros((M, n)) for k in STATS}
    snap = {k: layer.stats[k].copy() for k in STATS}
    hist_warm = None
    rates = None
    deltas = [1.0] * len(pool_list)

    for t in range(days):
        mo, wk = t // dpm, t // wd
        if t % dpm == 0:
            rates = factors.next_month(cal.drift[mo])
            for ch in chains:
                ch.forecast.bias[:] = 0.0          # B and the plan shift (H) last for the rest of a month
                ch.target_shift[:] = 0.0
            if mo == cal.warmup:
                hist_warm = [p.delay_hist.copy() for p in pool_list]
        assert rates is not None
        for ch, exp in zip(chains, expiries):
            gone = exp.pop(t, None)
            if gone is not None:
                ch.supplier_shift -= gone
                ch.supplier_shift[np.abs(ch.supplier_shift) < 1e-12] = 0.0
        # 1. arrivals of shipments
        for ch in chains:
            ch.arrivals(t)
        # 2-3. cases
        ep = cal.episode(t)
        items = layer.arrive(t, float(D[wk].sum() / (F * mu)), rates, ep)
        if len(pool_list) == 1:
            pool_list[0].add(items)
        else:
            for it in items:
                pool_list[pool_of_l[it.task]].add([it])
        # 4. pools
        for p, pool in enumerate(pool_list):
            deltas[p] = pool.open_day(t, pool.cap_day * float(cal.cap_mult[t]))
            eh_mult = 1.0
            if manual_load:      # load-dependent manual error (ADR 0022, case 13): 1 + s (rho_t - rho0)+
                eh_mult = 1.0 + float(inst.rv.s) * max(0.0, float(pool.rho[-1]) - float(inst.rv.rho0))
            for item, first, k in pool.work(t):
                layer.complete(item, first, k, deltas[p], eh_mult)
                if delay_unit is not None and k:
                    out["delay_cost"][mo] += delay_unit[item.task] * k * (t - item.day)
        # 5. events
        r_task = None
        if engine.interception:
            d_task = np.array(deltas)[pool_of]
            r_task = np.array([float(reviewer_r_o(np.array([rates.e_h[j]]), d_task[j], inst.rv, m=m_task[j])[0][0])
                               for j in range(n)])
        ev = engine.day(t, layer, rates.e_h, r_task)
        stakes = cal.stakes(t)
        for ch, Wt, exp, rec in zip(chains, weights, expiries, recs):
            c_task, n_task, c_orig = apply(engine, ev, Wt, ch, exp, stakes, physical)
            if Wt is not None:
                rec.event_cost_task[mo] += c_task
                rec.event_count_task[mo] += n_task
                rec.event_staked_task[mo] += stakes * n_task
                rec.event_cost_origin[mo] += c_orig
        week_end = t % wd == wd - 1
        for x, (ch, rec) in enumerate(zip(chains, recs)):
            # 6-7. gated flows, then end-customer demand
            ch.settle(t)
            s, lost = ch.serve(D[wk] / wd)
            rec.served[wk] += s
            rec.lost[wk] += lost
            # 8. the weekly review
            if week_end:
                rec.orders[wk] = ch.review(D[wk], t)
                rec.received[wk] = ch.received_cum - prev_recv[x]
                prev_recv[x] = ch.received_cum.copy()
                rec.trunc[wk] = ch.trunc_binds > prev_trunc[x]
                prev_trunc[x] = ch.trunc_binds.copy()
            # 9. costs of the day
            c = ch.daily_costs(lost, t)
            rec.holding[mo] += c["holding"]
            rec.pipeline[mo] += c["pipeline"]
            rec.backorder_e1[mo] += c["backorder_e1"]
            rec.backorder_internal[mo] += c["backorder_internal"]
            rec.lost_cost[mo] += c["lost"]
        if observer is not None:
            observer(t, dict(zip(names, chains)), layer, engine)
        if check_every and t % check_every == 0:
            for ch in chains:
                if not np.allclose(ch.positions_from_parts(t + 1), ch.ip, rtol=0, atol=1e-6 * mu):
                    raise AssertionError(f"inventory position identity broken on day {t}")
        # monthly counts of the case layer
        if t % dpm == dpm - 1:
            for k in STATS:
                cur = layer.stats[k]
                stats[k][mo] = cur - snap[k]
                snap[k] = cur.copy()

    # wages and hours per month from the pools' daily series
    for pool in pool_list:
        reg = np.asarray(pool.regular).reshape(M, dpm).sum(axis=1)
        ot = np.asarray(pool.overtime).reshape(M, dpm).sum(axis=1)
        out["hours_regular"] += reg
        out["hours_overtime"] += ot
    out["wages_regular"] = w * out["hours_regular"]
    out["wages_overtime"] = w * prem * out["hours_overtime"]
    out["opcost"] = stats["opcost"].sum(axis=1)
    for rec in recs:
        rec.event_cost = rec.event_cost_task.sum(axis=1)
    for ch, rec in zip(chains, recs):
        rec.chain = ch if keep_chains else None

    pools_out = []
    for p, pool in enumerate(pool_list):
        hw = hist_warm[p] if hist_warm is not None else np.zeros_like(pool.delay_hist)
        pools_out.append(dict(tasks=groups[p], H=float(pool.cap_day * dpm), rho=np.asarray(pool.rho),
                              delta=np.asarray(pool.delta), capacity=np.asarray(pool.capacity),
                              arrived=np.asarray(pool.arrived), regular=np.asarray(pool.regular),
                              overtime=np.asarray(pool.overtime), delay_hist=pool.delay_hist.copy(),
                              delay_hist_measured=pool.delay_hist - hw))
    meta = dict(instance=inst.hash(), arm=inst.arm, modes=modes.tolist(), scenario=vars(scenario).copy(),
                seed=seed, months=M, variants=[(v.name, v.keep_list(), v.propagate) for v in variants],
                pools=[[inst.task_ids[i] for i in g] for g in groups],
                switches=dict(physical_at_L=cfg.physical_at_L, interception=cfg.interception, human_D=cfg.human_D,
                              priority_queue=cfg.priority_queue, random_regime=cfg.random_regime,
                              manual_load=cfg.manual_load,
                              family=inst.family, reviewer=inst.rv.version),
                config={k: float(v) for k, v in cfg.p.items()})
    return RunResult(meta=meta, months=M, warmup=cal.warmup, measured=cal.measured, episode_month=cal.episode_month,
                     demand=D, stats=stats, pools=pools_out, pool_of_task=pool_of,
                     chains={v.name: r for v, r in zip(variants, recs)}, trace=engine.trace, layer=layer,
                     unit_L=unit_costs_L(inst), **out)
