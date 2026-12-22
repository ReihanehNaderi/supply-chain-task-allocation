"""Scenario v: episode months and segments (the model of article Section 3 and online supplement S1; ADR 0020, decision 6).

An episode of the rule family starts at the beginning of a month with probability p = nu / chi and
lasts J = ceil(max(1, tau_rules, tau_AI, tau_0)) months. In month j each component (rules, AI
context, people) is stale for the share sigma_cj = min(1, max(0, tau_c - (j - 1))) of the month.
The breakpoints sigma_cj cut the month into segments in which each component is stale or updated.
On the affected cases (the share chi of an exposed task's cases) the per-mode errors are computed by
segment and averaged; the M3 parts are kept per segment so that the MILP stays linear and exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import M1, M2A, M2B
from .core import escalation_share, mode_errors, roc_catch


@dataclass
class EpisodeMonth:
    j: int
    sigma: dict            # stale share of the month per component
    segments: list         # (length, stale_rules, stale_ai, stale_people)
    hours: np.ndarray      # pool hours per case in this state, (n, 6)
    aff_err: np.ndarray    # time-averaged error on affected cases, (n, 6); the M3 column is unused
    aff_m3: list           # per segment: (length, AI error a, reviewer's own error q), arrays over tasks


def stale_shares(reg, j: int) -> dict:
    return {c: min(1.0, max(0.0, tau - (j - 1))) for c, tau in
            (("rules", reg.tau_rules), ("ai", reg.tau_AI), ("people", reg.tau_0))}


def segments(sigma: dict) -> list:
    """Segments of [0, 1] cut at the stale shares; a component is stale over [0, sigma)."""
    bps = sorted({0.0, 1.0} | {v for v in sigma.values() if 0.0 < v < 1.0})
    out = []
    for a, b in zip(bps[:-1], bps[1:]):
        out.append((b - a, sigma["rules"] >= b - 1e-12, sigma["ai"] >= b - 1e-12, sigma["people"] >= b - 1e-12))
    return out


def affected_errors(inst, stale_rules: bool, stale_ai: bool, stale_people: bool):
    """Per-mode error on affected cases in one segment (the model of article Section 3 and online supplement S1)."""
    reg = inst.regime
    n = inst.n
    person = np.ones(n) if stale_people else inst.eH
    rule = np.ones(n) if stale_rules else inst.eR
    ai = reg.step_stale if stale_ai else reg.step_upd
    agent = reg.agent_stale if stale_ai else reg.agent_upd
    if stale_ai and reg.escalation == "none":
        # a stale AI applies the old rule as if it were correct: no discrimination (t = f, as at A = 0.5)
        t_a = s_a = np.full(n, inst.f_a)
        t_b = s_b = np.full(n, inst.f_b)
    else:
        t_a, t_b = roc_catch(inst.A, inst.f_a), roc_catch(inst.A, inst.f_b)
        s_a, s_b = escalation_share(ai, t_a, inst.f_a), escalation_share(ai, t_b, inst.f_b)
    err = mode_errors(person, rule, ai, agent, t_a, s_a, t_b, s_b, inst.phi, inst.pi, person, 1.0, inst.rv)
    return err, ai, person, s_a, s_b


def episode_months(inst) -> list[EpisodeMonth]:
    reg = inst.regime
    if reg is None or reg.p <= 0:
        return []
    ex = reg.exposed
    _, s_a0, _, s_b0 = inst.roc
    out = []
    for j in range(1, reg.months + 1):
        sig = stale_shares(reg, j)
        segs = segments(sig)
        aff = np.zeros((inst.n, inst.hours.shape[1]))
        m3_parts = []
        sa_aff = np.zeros(inst.n)
        sb_aff = np.zeros(inst.n)
        for length, sr, sa_, sp in segs:
            err, ai, person, s_a, s_b = affected_errors(inst, sr, sa_, sp)
            aff += length * err
            sa_aff += length * s_a
            sb_aff += length * s_b
            m3_parts.append((length, ai.copy(), person.copy()))
        hours = inst.hours.copy()
        chi = reg.chi
        hours[ex, M1] *= 1.0 + reg.gamma * sig["rules"]
        sbar_a = (1 - chi) * s_a0 + chi * sa_aff
        sbar_b = (1 - chi) * s_b0 + chi * sb_aff
        hours[ex, M2A] = (1.0 + reg.gamma * sig["ai"]) * sbar_a[ex] * inst.h0[ex]
        hours[ex, M2B] = (1.0 + reg.gamma * sig["ai"]) * sbar_b[ex] * inst.h0[ex]
        out.append(EpisodeMonth(j=j, sigma=sig, segments=segs, hours=hours, aff_err=aff, aff_m3=m3_parts))
    return out
