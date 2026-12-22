"""The case layer: each task's daily cases under its mode (the simulator specification in online supplement S4; ADR 0021,
decision 4; the model of article Section 3 and online supplement S1).

Arrivals: N_it ~ Poisson(V_i / 20 x d_t), with d_t the current end-customer demand relative to its mean for
demand-driven tasks and 1 for the others (ADR 0021, decision 4).

Common random numbers (the simulator specification in online supplement S4): every task-day draws its arrivals from the task's
arrival stream and n x 6 uniforms from its outcome stream, in a layout that is the same for every mode:

  slot 0 family | 1 affected (scenario v) | 2 a | 3 b | 4 c | 5 spare

Mode logic per case (a, b, c are the case's uniforms; p_AI, p_A and e_H are the month's):
  M0   pool work h0; an error on completion if c < e_H
  M1   covered if a < phi, a rule error at once if b < e_R; otherwise pool work h0, error on completion if c < e_H
  M2   the AI is wrong if a < p_AI; escalated if b < t (wrong) or b < f (correct); unescalated wrong outputs are
       errors at once; escalated cases are pool work h0 with error c < e_H on completion
  M3   the AI is wrong if a < p_AI; every case is pool work h_R; on completion at that day's delta: a wrong output
       stays wrong if c >= r, a correct output is overridden if c < o (r, o of the instance's reviewer)
  M4   the agent completes the case if a < pi, wrongly if b < p_A (at once); otherwise pool work h0 with error
       c < e_H on completion; mu monitoring hours per case go to the pool as an hours-only item
Each pool case keeps its own uniform, so a cohort split over days completes exactly.

Scenario v (the simulator specification in online supplement S4; the model of article Section 3 and online supplement S1): on the days of an episode, a case of an
exposed task is affected if its slot-1 uniform is below chi. Affected cases use the stale or updated inputs
of the day (rules and people err with probability 1 while stale; the AI step and the agent use their
stale or updated errors, not scaled by the month's factors; a stale AI is escalated at f), and they form
their own work items. While rules (or the AI context) are stale, the pool hours per case of an exposed
task's M1 exceptions (or M2 escalations) rise by (1 + gamma).

E4 documents (ADR 0021): each case of the import declaration E3-09 is one inbound lot; its
document is wrong if its spare uniform is below S41. The draw does not depend on the plan.
"""

from __future__ import annotations

import numpy as np

from allocation import M0, M1, M2A, M2B, M3, M4
from allocation.core import hardness, reviewer_r_o, roc_catch

from . import rng as rngmod
from .config import SimConfig
from .factors import Factors, MonthRates
from .pool import Pool, WorkItem

U_FAMILY, U_AFFECTED, U_A, U_B, U_C, U_SPARE = range(6)
SLOTS = 6
DEMAND_TYPES = {"quantity", "data-capture", "document-generation", "availability", "allocation", "matching",
                "policy-decision", "scheduling"}
DEMAND_EXTRA = {"E2-07"}                       # carrier selection follows the shipments
NOT_SCALED = {"E3-09", "E3-10", "E3-11"}       # the customs tasks (ADR 0021, decision 4)
_EMPTY_I = np.zeros(0, dtype=int)
_EMPTY_F = np.zeros(0)


def demand_driven(inst) -> np.ndarray:
    return np.array([(dt in DEMAND_TYPES or t in DEMAND_EXTRA) and t not in NOT_SCALED
                     for t, dt in zip(inst.task_ids, inst.decision_type)])


class CaseLayer:
    """Cases, outcomes and counters of every task under one plan."""

    def __init__(self, inst, modes, cfg: SimConfig, seed: int, families: int | None = None,
                 gating: set | None = None, check_feasible: bool = True, doc_task: str | None = None):
        self.inst, self.cfg = inst, cfg
        self.n = inst.n
        self.modes = np.asarray(modes, dtype=int)
        if self.modes.shape != (self.n,):
            raise ValueError("a plan gives one mode per task")
        if check_feasible and not inst.feasible[np.arange(self.n), self.modes].all():
            bad = [inst.task_ids[i] for i in np.flatnonzero(~inst.feasible[np.arange(self.n), self.modes])]
            raise ValueError(f"infeasible modes for {bad}")
        self.F = int(cfg["families"]) if families is None else int(families)
        self.dpm = float(cfg["days_per_month"])
        self.arr_rng, self.out_rng = rngmod.task_streams(seed, self.n)
        self.scaled = demand_driven(inst)
        t_a, t_b = roc_catch(inst.A, inst.f_a), roc_catch(inst.A, inst.f_b)
        self.t = np.where(self.modes == M2A, t_a, t_b)
        self.f = np.where(self.modes == M2A, inst.f_a, inst.f_b)
        self.gating = np.array([t in (gating or set()) for t in inst.task_ids])
        n = self.n
        self.A_cum = np.zeros(n)             # cases arrived
        self.C_cum = np.zeros(n)             # cases done
        self.stats = {k: np.zeros(n) for k in (
            "arrivals", "pool_cases", "pool_hours", "err_now", "err_done", "escalated", "covered", "agent_done",
            "ai_wrong", "m3_wrong", "m3_caught", "m3_correct", "m3_overridden", "opcost")}
        self.err_now = np.zeros((n, self.F))    # today's errors at once, by family
        self.err_done = np.zeros((n, self.F))   # today's errors on completion, by family
        self.auto_today = np.zeros(n)           # today's cases done on arrival (automated outcomes)
        self.pool_today = np.zeros(n)           # today's pool cases completed
        self.docs_today = np.zeros(self.F)      # today's wrong E4 documents, by family
        self.doc_task = inst.task_ids.index(doc_task) if doc_task is not None else -1
        self.doc_rate = float(cfg["e4_document_error"]) if doc_task is not None else 0.0
        # per-task constants as plain floats (the daily loop runs over tasks)
        self._c = {
            "lam": (inst.V / self.dpm).tolist(), "scaled": self.scaled.tolist(), "mode": self.modes.tolist(),
            "h0": inst.h0.astype(float).tolist(), "hR": inst.hR.astype(float).tolist(),
            "mu": inst.mu.astype(float).tolist(), "phi": inst.phi.astype(float).tolist(),
            "eR": inst.eR.astype(float).tolist(), "cR": inst.cR.astype(float).tolist(),
            "cAI": inst.cAI.astype(float).tolist(), "kcAI": (inst.kappa * inst.cAI).astype(float).tolist(),
            "pi": inst.pi.astype(float).tolist(), "t": self.t.tolist(), "f": self.f.tolist(),
            "gating": self.gating.tolist(),
        }
        self._rev_cache: dict = {}
        self._m = hardness(inst.rv, n).tolist()   # the reviewer's hardness per task (ADR 0022, case 12)

    # ---- arrivals --------------------------------------------------------------------------------
    def arrive(self, day: int, d_t: float, rates: MonthRates, episode=None) -> list:
        """-3: today's cases. Returns the pool work items; today's errors at once are in err_now.

        episode: None, or the day's scenario v state (`scenarios.EpisodeDay`).
        """
        st, c_ = self.stats, self._c
        self.err_now[:] = 0.0
        self.err_done[:] = 0.0
        self.auto_today[:] = 0.0
        self.pool_today[:] = 0.0
        self.docs_today[:] = 0.0
        items = []
        F = self.F
        p_ai, p_a, e_h = rates.p_ai.tolist(), rates.p_a.tolist(), rates.e_h.tolist()
        for i in range(self.n):
            k = int(self.arr_rng[i].poisson(c_["lam"][i] * (d_t if c_["scaled"][i] else 1.0)))
            U = self.out_rng[i].random((k, SLOTS))          # fixed layout, whatever the mode
            if k == 0:
                continue
            fam = (U[:, U_FAMILY] * F).astype(int)
            m = c_["mode"][i]
            st["arrivals"][i] += k
            self.A_cum[i] += k
            if i == self.doc_task and self.doc_rate > 0:
                bad = U[:, U_SPARE] < self.doc_rate
                if bad.any():
                    self.docs_today += np.bincount(fam[bad], minlength=F)
            if m == M4 and c_["mu"][i] > 0:
                items.append(WorkItem(task=i, day=day, kind="hours", h=k * c_["mu"][i], n=0,
                                      fam=_EMPTY_I, u=_EMPTY_F, wrong=None, e_h=0.0, gating=c_["gating"][i]))
                st["pool_hours"][i] += k * c_["mu"][i]
            if episode is None or not episode.exposed[i]:
                self._cases(i, m, day, fam, U, p_ai[i], p_a[i], e_h[i], c_["eR"][i], c_["t"][i], 1.0, 1.0, items)
                continue
            # an exposed task on a day of an episode: affected cases use the day's stale or updated inputs
            hm1 = 1.0 + episode.gamma if episode.stale_rules else 1.0
            hm2 = 1.0 + episode.gamma if episode.stale_ai else 1.0
            aff = U[:, U_AFFECTED] < episode.chi
            if not aff.all():
                keep = ~aff
                self._cases(i, m, day, fam[keep], U[keep], p_ai[i], p_a[i], e_h[i], c_["eR"][i], c_["t"][i],
                            hm1, hm2, items)
            if aff.any():
                person = 1.0 if episode.stale_people else e_h[i]
                rule = 1.0 if episode.stale_rules else c_["eR"][i]
                t_aff = c_["f"][i] if episode.flat else c_["t"][i]
                self._cases(i, m, day, fam[aff], U[aff], float(episode.ai[i]), float(episode.agent[i]), person,
                            rule, t_aff, hm1, hm2, items)
        return items

    def _cases(self, i: int, m: int, day: int, fam: np.ndarray, U: np.ndarray, p_ai: float, p_a: float, e_h: float,
               e_r: float, t: float, hm1: float, hm2: float, items: list) -> None:
        """The mode logic for a set of cases of task i with the given inputs (the model of article Section 3 and online supplement S1)."""
        st, c_, cnt, F = self.stats, self._c, np.count_nonzero, self.F
        k = len(fam)
        a, b, c = U[:, U_A], U[:, U_B], U[:, U_C]
        pool = now_err = wrong = None                       # pool None: every case goes to the pool
        kind, h = "human", c_["h0"][i]
        if m == M1:
            cov = a < c_["phi"][i]
            ncov = cnt(cov)
            st["covered"][i] += ncov
            st["opcost"][i] += ncov * c_["cR"][i]
            now_err = cov & (b < e_r)
            pool = ~cov
            h = h * hm1
        elif m == M2A or m == M2B:
            w = a < p_ai
            esc = np.where(w, b < t, b < c_["f"][i])
            st["ai_wrong"][i] += cnt(w)
            st["escalated"][i] += cnt(esc)
            st["opcost"][i] += k * c_["cAI"][i]
            now_err = w & ~esc
            pool = esc
            h = h * hm2
        elif m == M3:
            wrong = a < p_ai
            st["ai_wrong"][i] += cnt(wrong)
            st["opcost"][i] += k * c_["cAI"][i]
            kind, h = "review", c_["hR"][i]
        elif m == M4:
            done = a < c_["pi"][i]
            st["agent_done"][i] += cnt(done)
            st["opcost"][i] += k * c_["kcAI"][i]
            now_err = done & (b < p_a)
            pool = ~done
        elif m != M0:
            raise ValueError(f"unknown mode {m}")
        if now_err is not None:
            ne = cnt(now_err)
            if ne:
                self.err_now[i] += np.bincount(fam[now_err], minlength=F)
                st["err_now"][i] += ne
        if pool is None:
            npool, pf, pu, pw = k, fam, c, wrong
        else:
            npool = int(cnt(pool))
            pf, pu, pw = fam[pool], c[pool], None
        self.C_cum[i] += k - npool                           # automated outcomes are done on arrival
        self.auto_today[i] += k - npool
        if npool:
            st["pool_cases"][i] += npool
            st["pool_hours"][i] += npool * h
            items.append(WorkItem(task=i, day=day, kind=kind, h=h, n=npool, fam=pf, u=pu, wrong=pw,
                                  e_h=e_h, gating=c_["gating"][i]))

    # ---- completions ---------------------------------------------------------------------------
    def complete(self, item: WorkItem, first: int, k: int, d_t: float, eh_mult: float = 1.0) -> None:
        """k cases of an item are done today at review quality d_t.

        eh_mult: the multiplier of a person's error on today's person work (load-dependent manual error,
        ADR 0022 case 13; 1.0 in the base case). Reviews keep the reviewer's own error q."""
        if item.kind == "hours" or k == 0:
            return
        i, st, cnt = item.task, self.stats, np.count_nonzero
        sl = slice(first, first + k)
        u, fam = item.u[sl], item.fam[sl]
        if item.kind == "review":
            r, o = self.review(item.e_h, d_t, self._m[i])
            assert item.wrong is not None
            w = item.wrong[sl]
            caught, over = w & (u < r), ~w & (u < o)
            nw, nc, no = cnt(w), cnt(caught), cnt(over)
            st["m3_wrong"][i] += nw
            st["m3_caught"][i] += nc
            st["m3_correct"][i] += k - nw
            st["m3_overridden"][i] += no
            ne = nw - nc + no
            err = (w & ~caught) | over
        else:
            err = u < (item.e_h if eh_mult == 1.0 else min(1.0, item.e_h * eh_mult))
            ne = cnt(err)
        if ne:
            self.err_done[i] += np.bincount(fam[err], minlength=self.F)
            st["err_done"][i] += ne
        self.C_cum[i] += k
        self.pool_today[i] += k

    def review(self, q: float, d: float, m: float | None = None) -> tuple[float, float]:
        """Catch and override probabilities of M3 at review quality d (allocation.core.reviewer_r_o).

        m: the task's hardness factor (None: the reviewer's scalar m)."""
        m = float(self.inst.rv.m) if m is None else m
        key = (q, d, m)
        hit = self._rev_cache.get(key)
        if hit is None:
            r, o = reviewer_r_o(np.array([q]), d, self.inst.rv, m=m)
            hit = (float(r[0]), float(o[0]))
            if len(self._rev_cache) > 4096:
                self._rev_cache.clear()
            self._rev_cache[key] = hit
        return hit

    def errors(self) -> np.ndarray:
        return self.stats["err_now"] + self.stats["err_done"]


def run_cases(inst, modes, cfg: SimConfig, days: int, seed: int, rates: MonthRates | None = None, d=1.0,
              capacity=None, check_feasible: bool = True, gating: set | None = None) -> dict:
    """The case layer and the pool without the chain (the configuration of V4-V6).

    rates: a fixed month (V4) or None (monthly factors from the factor stream). d: demand ratio, a scalar or
    one value per day. capacity: None (H/20), a scalar, or one value per day.
    """
    layer = CaseLayer(inst, modes, cfg, seed, gating=gating, check_feasible=check_feasible)
    pool = Pool(cfg, inst.rv, inst.H, inst.n)
    factors = None if rates is not None else Factors(inst, cfg, rngmod.stream(seed, "factors"))
    dpm = int(cfg["days_per_month"])
    month = rates
    d_arr = np.broadcast_to(np.asarray(d, dtype=float), (days,))
    cap = None if capacity is None else np.broadcast_to(np.asarray(capacity, dtype=float), (days,))
    for t in range(days):
        if t % dpm == 0 and factors is not None:
            month = factors.next_month()
        assert month is not None
        pool.add(layer.arrive(t, float(d_arr[t]), month))
        d_t = pool.open_day(t, None if cap is None else float(cap[t]))
        for item, first, k in pool.work(t):
            layer.complete(item, first, k, d_t)
    return {"layer": layer, "pool": pool}

