"""Errors become events, and events propagate (the simulator specification in online supplement S4; ADR 0021, decisions 8-9).

Every effective error of a day is counted in a cell (task j, origin o, family f). The origin is the task
whose own error started it, or E4 for a wrong supplier document. Cells and the sizes of their events are
drawn once per day from the `events` stream; each chain of the run applies the cells whose origin is in its
keep set (`apply`). The paired error-free chain applies none.

Propagation along an injected link j -> k sends Binomial(count, P_jk) induced errors per (origin, family)
cell, the law of one Bernoulli trial per error. An induced error joins the first cohort that k completes on
a later day. The nine dynamic links inject nothing except under `physical_at_L`.

Case share (section 6): one case of task i concerns q_i = mu x 4 x F / V_i units of its family.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from allocation import M0, M3
from allocation.core import hardness

from . import rng as rngmod
from .config import SimConfig
from .inventory import E1, E2, E3

MECHANISM = {
    "E1-02": "A", "E2-04": "A", "E3-04": "A", "E3-08": "A",
    "E1-01": "B",
    "E2-01": "C", "E2-08": "C", "E3-01": "C", "E3-15": "C", "E3-09": "C",
    "E2-09": "C'", "E3-16": "C'",
    "E2-02": "D", "E2-03": "D", "E3-02": "D",
    "E1-03": "E", "E1-04": "E", "E2-05": "E", "E2-06": "E", "E3-12": "E", "E3-14": "E",
    "E1-05": "E", "E1-06": "E", "E2-10": "E", "E2-11": "E", "E3-13": "E", "E3-17": "E", "E3-18": "E",
    "E2-07": "F", "E3-07": "F", "E3-06": "F",
    "E3-10": "G",
    "E3-03": "H", "E3-05": "H",
    "E3-11": "I",
}

DYNAMIC_LINKS = frozenset({
    ("E1-01", "E1-02"), ("E1-02", "E2-04"), ("E2-04", "E3-03"), ("E3-03", "E3-04"), ("E3-03", "E3-05"),
    ("E3-04", "E3-08"), ("E3-05", "E3-08"), ("E3-07", "E3-08"), ("E3-09", "E3-12"),
})

# physical effect of one error: (kind, echelon, delay parameter)
EFFECTS = {
    "E1-02": ("order", E1, None), "E2-04": ("order", E2, None), "E3-04": ("order", E3, None),
    "E3-08": ("order", E3, None),
    "E1-01": ("forecast", None, None),
    "E2-01": ("dispatch", E1, "doc_delay"), "E2-08": ("dispatch", E1, "doc_delay"),
    "E3-01": ("dispatch", E2, "doc_delay"), "E3-15": ("dispatch", E2, "doc_delay"),
    "E3-09": ("arrival", E3, "clearance_delay"),
    "E2-07": ("dispatch", E1, "carrier_delay"),
    "E3-07": ("supplier", None, None),
    "E3-03": ("target", E3, None),
    "E3-05": ("arrival", E3, "production_delay"),
}

NO_DIRECT_COST = frozenset({"E3-06", "E3-11"})    # they act through P only
E4_TARGETS = ("E3-09", "E3-12", "E3-14")          # a wrong E4 document enters the declaration, booking and match
DOC_TASK = "E3-09"


def cost_basis(task: str) -> str:
    """'L' (L_i), 'S37' (handling cost) or 'none', in the base case (the simulator specification in online supplement S4)."""
    if task in NO_DIRECT_COST:
        return "none"
    if task == "E3-07" or MECHANISM[task] in ("A", "B", "H"):
        return "S37"
    return "L"


def case_share(inst, cfg: SimConfig) -> np.ndarray:
    """q_i = mu x (weeks per month) x F / V_i units of a family per case."""
    weeks = float(cfg["days_per_month"]) / float(cfg["review_days"])
    return float(cfg["mu_week"]) * weeks * float(cfg["families"]) / np.maximum(inst.V.astype(float), 1.0)


def unit_costs(inst, cfg: SimConfig) -> np.ndarray:
    """Direct cost of one error per task (before the stakes of scenario v)."""
    if cfg.physical_at_L:
        return inst.L.astype(float).copy()
    out = np.zeros(inst.n)
    for i, t in enumerate(inst.task_ids):
        basis = cost_basis(t)
        out[i] = inst.L[i] if basis == "L" else (cfg["handling_cost"] if basis == "S37" else 0.0)
    return out


def unit_costs_L(inst) -> np.ndarray:
    """The L basis (ADR 0021): every task's own error at its L_i, as in the MILP.

    The upper bound on the direct cost of a physical error; the base prices the internal decisions at S37.
    The physical effects and the propagation are those of the run itself.
    """
    return inst.L.astype(float).copy()


def injection_matrix(inst, cfg: SimConfig) -> np.ndarray:
    """P with the dynamic links removed, except under `physical_at_L` (every link injected)."""
    P = np.asarray(inst.P, dtype=float).copy()
    if not cfg.physical_at_L:
        pos = {t: i for i, t in enumerate(inst.task_ids)}
        for a, b in DYNAMIC_LINKS:
            if a in pos and b in pos:
                P[pos[a], pos[b]] = 0.0
    return P


@dataclass
class DayEvents:
    day: int
    E: np.ndarray            # effective errors (task, origin, family), integer counts
    sizes: dict              # task index -> (origin, family) sizes of its physical events
    active: np.ndarray       # tasks with at least one effective error today


class EventEngine:
    """Effective errors, propagation, interception, E4 documents and event sizes of one run."""

    def __init__(self, inst, cfg: SimConfig, modes, seed: int, trace: bool = False):
        ids = list(inst.task_ids)
        missing = [t for t in ids if t not in MECHANISM]
        if missing:
            raise ValueError(f"tasks without an event mechanism: {missing}")
        self.inst, self.cfg = inst, cfg
        self.n = n = inst.n
        self.O = n + 1                              # origins: the tasks, then E4
        self.F = F = int(cfg["families"])
        self.modes = np.asarray(modes, dtype=int)
        self.rng = rngmod.stream(seed, "events")
        self.q = case_share(inst, cfg)
        P = injection_matrix(inst, cfg)
        self.links = [[(int(k), float(P[j, k])) for k in np.flatnonzero(P[j] > 0)] for j in range(n)]
        self.pending = np.zeros((n, self.O, F), dtype=np.int64)
        self.fresh = np.zeros((n, self.O, F), dtype=np.int64)
        self.E = np.zeros((n, self.O, F), dtype=np.int64)
        pos = {t: i for i, t in enumerate(ids)}
        self.e4_targets = [pos[t] for t in E4_TARGETS if t in pos]
        self.kind = [EFFECTS[t][0] if t in EFFECTS else None for t in ids]
        self.unit = unit_costs(inst, cfg)
        self.interception = cfg.interception
        self.m = hardness(inst.rv, n).astype(float)   # per task (ADR 0022, case 12); the scalar m otherwise
        self.inject: dict = {}                      # day -> [(task index, family, count)], for traces (V12)
        self.trace = [] if trace else None
        lead3 = float(cfg["lead_E3"]) / float(cfg["review_days"])
        V = np.maximum(inst.V.astype(float), 1.0)
        self.plan_unit = cfg["plan_bias"] * cfg["mu_week"] * lead3 * F / V
        self.supplier_unit = F / (V * cfg["supplier_shift_months"])

    # ---- the day's effective errors -------------------------------------------------------------
    def day(self, t: int, layer, e_h: np.ndarray, r_task: np.ndarray | None = None) -> DayEvents:
        """today's effective errors, their propagation and the sizes of their events.

        layer: the case layer after today's completions. e_h: the month's human error per task (the q of the
        interception). r_task: the M3 catch probability per task at today's review quality.
        """
        n, F = self.n, self.F
        E = self.E
        E[:] = 0
        own = np.rint(layer.err_now + layer.err_done).astype(np.int64)
        idx = np.arange(n)
        E[idx, idx, :] = own
        for j, f, c in self.inject.pop(t, []):
            E[j, j, f] += c
        # induced errors waiting for task j join the cohort it completes today
        done = layer.auto_today + layer.pool_today
        waiting = self.pending.reshape(n, -1).any(axis=1)
        for j in np.flatnonzero(waiting & (done > 0)).tolist():
            cnt = self.pending[j].copy()
            self.pending[j] = 0
            if self.interception:
                p = self._catch(j, layer, e_h, r_task)
                if p > 0:
                    nz = np.nonzero(cnt)
                    cnt[nz] -= self.rng.binomial(cnt[nz], min(1.0, p))
            E[j] += cnt
        # wrong E4 documents: one induced error each at E3-09, E3-12 and E3-14, origin E4
        docs = np.rint(layer.docs_today).astype(np.int64)
        if docs.any():
            for k in self.e4_targets:
                self.fresh[k, n, :] += docs
        # propagation along the injected links
        active = np.flatnonzero(E.reshape(n, -1).any(axis=1))
        for j in active.tolist():
            if not self.links[j]:
                continue
            nz = np.nonzero(E[j])
            cnts = E[j][nz]
            for k, p in self.links[j]:
                new = self.rng.binomial(cnts, p)
                if new.any():
                    self.fresh[k][nz] += new
        self.pending += self.fresh
        self.fresh[:] = 0
        sizes = {j: self._sizes(j, E[j]) for j in active.tolist() if self.kind[j] is not None}
        if self.trace is not None:
            for j in active:
                for o, f in zip(*np.nonzero(E[j])):
                    self.trace.append((t, int(j), int(o), int(f), int(E[j, o, f])))
        return DayEvents(day=t, E=E, sizes=sizes, active=active)

    def _catch(self, j: int, layer, e_h: np.ndarray, r_task: np.ndarray | None) -> float:
        """Interception probability of an induced error reaching task j today (ADR 0015, decision 4)."""
        m = int(self.modes[j])
        person = 1.0 - min(1.0, float(self.m[j]) * float(e_h[j]))
        if m == M3:
            return 0.0 if r_task is None else float(r_task[j])
        if m == M0:
            return person
        done = float(layer.auto_today[j] + layer.pool_today[j])
        return person * float(layer.pool_today[j]) / done if done > 0 else 0.0

    def _sizes(self, j: int, Ej: np.ndarray) -> np.ndarray:
        """Sizes per (origin, family) of task j's physical events; drawn once, shared by every chain."""
        kind, cfg = self.kind[j], self.cfg
        out = np.zeros(Ej.shape)
        nz = np.nonzero(Ej)
        c = Ej[nz]
        if kind == "order":                    # omitted or duplicated line (+-q), a share S22 ten times (+9q)
            gross = self.rng.binomial(c, cfg["line_error_gross_share"])
            plus = self.rng.binomial(c - gross, 0.5)
            out[nz] = self.q[j] * (9 * gross + plus - (c - gross - plus))
        elif kind == "forecast":               # +-S23 q on the family's forecast level
            plus = self.rng.binomial(c, 0.5)
            out[nz] = cfg["forecast_case_bias"] * self.q[j] * (2 * plus - c)
        elif kind == "target":                 # +-S29 mu L3 F / V on E3's target
            plus = self.rng.binomial(c, 0.5)
            out[nz] = self.plan_unit[j] * (2 * plus - c)
        elif kind == "supplier":               # a share F / (V S28) of the family's E4 inbound
            out[nz] = self.supplier_unit[j] * c
        else:                                  # dispatch or arrival delays: q units per error
            out[nz] = self.q[j] * c
        return out


@dataclass
class Variant:
    """One chain of a run: the errors it keeps (by origin) and whether it keeps their propagation.

    keep: "all", "none", or task ids (and "E4" for the supplier's documents). With propagate False only a
    task's own errors are kept, not the errors they induce (the commensurability check V13).
    """
    name: str
    keep: str | Iterable[str] = "all"
    propagate: bool = True

    def keep_list(self) -> str | list:
        return self.keep if isinstance(self.keep, str) else sorted(self.keep)


def origin_weights(variant: Variant, task_ids: list) -> np.ndarray | None:
    """W[j, o] = 1 if the chain applies the cells of task j with origin o; None if it applies none."""
    n = len(task_ids)
    if variant.keep == "none":
        return None
    if variant.keep == "all":
        keep = np.ones(n + 1, dtype=bool)
    else:
        names = set(variant.keep)
        unknown = names - set(task_ids) - {"E4"}
        if unknown:
            raise ValueError(f"unknown origins {sorted(unknown)}")
        keep = np.array([t in names for t in task_ids] + ["E4" in names])
    W = np.repeat(keep[None, :].astype(float), n, axis=0)
    if not variant.propagate:
        W = W * np.eye(n, n + 1)
    return W if W.any() else None


def apply(engine: EventEngine, ev: DayEvents, W: np.ndarray | None, chain, expiry: dict, stakes: np.ndarray,
          physical: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply today's cells kept by W to one chain. Returns (cost per task, errors per task, cost per origin).

    Physical effects (unless `physical_at_L`) go to the chain's hooks; a supplier share expires after S28
    months through `expiry` (day -> shares per family).
    """
    n = engine.n
    zero_n = np.zeros(n)
    if W is None or ev.active.size == 0:
        return zero_n, zero_n, np.zeros(engine.O)
    E = ev.E
    counts = np.einsum("jo,jof->jf", W, E)                 # kept errors per task and family
    per_task = counts.sum(axis=1)
    unit = engine.unit * stakes
    cost_task = unit * per_task
    cost_origin = np.einsum("j,jo,jo->o", unit, W, E.sum(axis=2))
    if physical:
        cfg = engine.cfg
        for j, S in ev.sizes.items():
            s = W[j] @ S                                    # kept size per family
            if not s.any():
                continue
            kind, k, delay = EFFECTS[engine.inst.task_ids[j]]
            if kind == "order":
                chain.order_adjust[k] += s
            elif kind == "forecast":
                chain.forecast.bias += s
            elif kind == "target":
                chain.target_shift[k] += s
            elif kind == "supplier":
                chain.supplier_shift += s
                due = ev.day + int(round(cfg["supplier_shift_months"] * cfg["days_per_month"]))
                expiry[due] = expiry.get(due, 0.0) + s
            else:
                ledgers = chain.dispatch_delay[k] if kind == "dispatch" else chain.arrival_delay[k]
                extra = int(round(cfg[delay]))
                for f in np.flatnonzero(s > 0):
                    ledgers[f].append([float(s[f]), extra])
    return cost_task, per_task, cost_origin
