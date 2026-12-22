"""The levers of the Stage 9 design (ADR 0022, decisions 5, 8 and 10): pure functions of an `Instance`.

Each returns a new instance through `dataclasses.replace` (the cached properties L~, H, K, ... are rebuilt)
and records what it changed in the provenance, so that the instance hash changes with the lever.

- scale_P        P_scale: every propagation intensity times k (decision 5). P is acyclic, so L~ exists at
                 every scale; what binds is that a scaled P_ij stays a probability (the simulator draws
                 Binomial(count, P_ij) on injected links).
- disperse_eai   the dispersion construct k: e^AI_i <- e_bar + k (e^AI_i - e_bar), k in [0, 1] (decision 5, D1).
- ai_accuracy    the AI-accuracy multiplier a on e^AI and e^A together, capped at 1, with the ceiling-lifted
                 variant (decision 5, the mode map). The stale rates of scenario v are not changed.
- doc_checked_m  m = 1 for the tasks checked against a document (decision 8, case 12; ADR 0019 decision 12).
- lift_m4        the M4 exclusion of E3-06 and E3-07 lifted (decision 10; ADR 0016 decision 7).
- subset         a sub-instance on some tasks, with L := L~ of the full chain and P := 0 (decision 10, the
                 single-firm portfolio; exact because the MILP uses P only through L~).
"""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from allocation import M4
from allocation.data import Instance

DOC_TYPES = ("matching", "data-capture", "document-generation")
M4_EXCLUDED = ("E3-06", "E3-07")


def _prov(inst: Instance, **notes) -> dict:
    out = dict(inst.provenance)
    for k, v in notes.items():
        out[f"lever:{k}"] = v
    return out


def scale_P(inst: Instance, k: float) -> Instance:
    """Every P_ij times k. Raises if a scaled intensity would exceed 1."""
    k = float(k)
    if k < 0:
        raise ValueError("P_scale must be non-negative")
    top = float(inst.P.max()) * k if inst.P.size else 0.0
    if top > 1.0 + 1e-12:
        raise ValueError(f"P_scale {k} gives an intensity of {top:.3f} > 1")
    return replace(inst, P=inst.P * k, provenance=_prov(inst, P_scale=repr(k)))


def disperse_eai(inst: Instance, k: float) -> Instance:
    """e^AI_i <- e_bar + k (e^AI_i - e_bar), the unweighted mean e_bar kept; k in [0, 1]."""
    k = float(k)
    if not 0.0 <= k <= 1.0:
        raise ValueError("the dispersion k must lie in [0, 1] (ADR 0022, D1)")
    if k == 1.0:
        return inst                       # k = 1 is the base instance itself, bit for bit
    e = inst.eAI.astype(float)
    bar = float(e.mean())
    # (1 - k) e_bar + k e: the same value as e_bar + k (e - e_bar), written so that no rate rounds below 0
    return replace(inst, eAI=(1.0 - k) * bar + k * e, provenance=_prov(inst, k=repr(k)))


def cv(x) -> float:
    """Coefficient of variation across tasks (population standard deviation over the mean)."""
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    return float(x.std() / m) if m > 0 else float("nan")


def ai_accuracy(inst: Instance, a: float, high: Instance | None = None) -> Instance:
    """e^AI and e^A times a, capped at 1. With `high`, zero base rates first take the high level's value
    (the ceiling-lifted variant: the Stage 6 ceiling rule's upper bound, ADR 0019)."""
    a = float(a)
    if a < 0:
        raise ValueError("the multiplier a must be non-negative")
    eAI, eA = inst.eAI.astype(float), inst.eA.astype(float)
    note = repr(a)
    if high is not None:
        if high.task_ids != inst.task_ids:
            raise ValueError("the high instance must have the same tasks")
        eAI = np.where(eAI == 0.0, high.eAI.astype(float), eAI)
        eA = np.where(eA == 0.0, high.eA.astype(float), eA)
        note += " (ceiling-lifted)"
    return replace(inst, eAI=np.minimum(1.0, a * eAI), eA=np.minimum(1.0, a * eA),
                   provenance=_prov(inst, ai_accuracy=note))


def doc_checked_m(inst: Instance, types=DOC_TYPES) -> Instance:
    """The reviewer's hardness m = 1 on the tasks whose decision type is checked against a document."""
    m = tuple(1.0 if dt in types else float(inst.rv.m) for dt in inst.decision_type)
    return replace(inst, rv=replace(inst.rv, m_task=m), provenance=_prov(inst, doc_checked_m=",".join(types)))


def lift_m4(inst: Instance, tasks=M4_EXCLUDED) -> Instance:
    """Allow M4 on the given tasks."""
    feas = inst.feasible.copy()
    pos = {t: i for i, t in enumerate(inst.task_ids)}
    for t in tasks:
        feas[pos[t], M4] = True
    return replace(inst, feasible=feas, provenance=_prov(inst, lift_m4=",".join(tasks)))


def subset(inst: Instance, ids) -> Instance:
    """The sub-instance on the tasks `ids` (in that order), with L := L~ of the full instance and P := 0.

    Every per-task array, list, the regime's per-task arrays and a per-task m are sliced. The pool of the
    sub-instance is H = s_pool sum_ids V h0, the simulator's H of a pool made of these tasks."""
    pos = {t: i for i, t in enumerate(inst.task_ids)}
    idx = np.array([pos[t] for t in ids], dtype=int)
    n, k = inst.n, idx.size
    Lt = inst.Lt.copy()
    kw = {}
    for f in fields(inst):
        v = getattr(inst, f.name)
        if f.name == "L":
            kw["L"] = Lt[idx]
        elif f.name == "P":
            kw["P"] = np.zeros((k, k))
        elif f.name == "rv":
            kw["rv"] = v if v.m_task is None else replace(v, m_task=tuple(np.asarray(v.m_task)[idx].tolist()))
        elif f.name == "regime":
            if v is not None:
                kw["regime"] = replace(v, **{g.name: getattr(v, g.name)[idx] for g in fields(v)
                                             if isinstance(getattr(v, g.name), np.ndarray)})
        elif f.name == "provenance":
            kw["provenance"] = _prov(inst, subset=",".join(ids))
        elif isinstance(v, list) and len(v) == n:
            kw[f.name] = [v[i] for i in idx]
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            kw[f.name] = v[idx].copy()
    return replace(inst, **kw)


def combine_modes(full_modes, sub_modes, full_ids, sub_ids) -> np.ndarray:
    """A full plan with the sub-plan's modes on its tasks (the single-firm simulation)."""
    out = np.asarray(full_modes, dtype=int).copy()
    pos = {t: i for i, t in enumerate(full_ids)}
    for t, m in zip(sub_ids, sub_modes):
        out[pos[t]] = int(m)
    return out
