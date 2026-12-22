"""The one-at-a-time rows of `data/calibrated_params/stage6-sweeps.csv` as changes of an instance (ADR 0022,
decision 9).

Each OAT row is one row of the Stage 6 parameter table (param, scope, arm); `build_stage6_params.py` derived
every task value from such a row and recorded which in the task table's `derived_from`. A row at a level
therefore moves exactly the tasks whose value it is, and the values derived from them:

- global parameters (the reviewer, the factors, the pool, the regime, w, e^R, c^R) are a `levels` entry of
  `build_instance` (`GLOBAL_LEVELS`);
- tiers and decision types (V_i, L_i, phi_i, eH, h0, hR) and the AI and agent rows per arm (eAI, A, cAI, pi,
  eA, kappa) move the tasks whose `derived_from` names them; h0 carries the values defined as multiples of it
  (hR = hR_ratio x h0 outside the A4 types, mu = mu_frac x h0);
- hR_ratio and mu_frac move those multiples; k (fields per case) moves eH = 1 - (1 - p)^k, h0 = k t + overhead
  and hR = k t_check + overhead of its decision type jointly, as the build derived them;
- F_im and P_ij tiers move one tier of the fixed costs or of the propagation links.

The task table's per-task value at the level is used ("absolute", the calibrated instances). A synthetic
stand-in (smoke tests, the dress rehearsal) takes the same relative change instead ("relative").
`chi_window` (OAT-175) is 36 x rule volatility (OAT-176): the same instance, an alias, run once.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from allocation import M1, M2A, M2B, M3, M4
from allocation.data import CAL, LINKS, RAW

SWEEPS = CAL / "stage6-sweeps.csv"
TASKS = CAL / "stage6-task-parameters.csv"
PARAMS = CAL / "stage6-parameters.csv"
ASSUMPTIONS = RAW / "stage6-assumptions.csv"

# OAT param -> the `levels` name of build_instance (global rows)
GLOBAL_LEVELS = {
    "beta0": "beta0", "s": "s", "m": "m", "rho0": "rho0", "beta_max": "beta_max", "var_S": "var_S",
    "var_D": "var_D", "rho_D": "rho_D", "rho_S": "rho_S", "w": "w", "s_pool": "s_pool", "rho_max": "rho_max",
    "e^R_i": "eR", "c^R_i": "cR", "r0_robustness": "r0_v1", "o_robustness": "o_v1",
    "tau_rules": "tau_rules", "tau_AI": "tau_AI", "tau_0": "tau_0", "gamma": "gamma", "eta": "eta",
    "rule_volatility": "nu", "chi_window": "nu",
}
# OAT param -> (task-table param, Instance field) for the rows that move tasks
TASK_FIELDS = {"V_i": ("V_i", "V"), "L_i": ("L_i", "L"), "phi_i": ("phi_i", "phi"), "eH": ("q (= eH)", "eH"),
               "h0": ("h0", "h0"), "hR": ("hR", "hR"), "eAI": ("eAI", "eAI"), "A": ("A", "A"),
               "cAI": ("cAI", "cAI"), "pi": ("pi", "pi"), "eA": ("eA", "eA"), "kappa": ("kappa", "kappa")}
F_COLS = {"M1": (M1,), "M2": (M2A, M2B), "M3": (M3,), "M4": (M4,)}
REGIME_ROWS = ("OAT-175", "OAT-176", "OAT-177", "OAT-178", "OAT-179", "OAT-180", "OAT-181", "OAT-182", "OAT-183")
ALIASES = {"OAT-175": "OAT-176"}          # chi_window = 36 x rule volatility: the same instance
GAMMA_ONLY = ("OAT-006", "OAT-172")       # var_S, var_D (ADR 0022, decision 9)
PROBIT_ONLY = ("OAT-173", "OAT-174")      # rho_D, rho_S
GLOBAL_REVIEWER = ("r0_robustness", "o_robustness")    # act only under the version 1 reviewer


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def rows() -> dict:
    """The OAT rows by sweep id."""
    return {r["sweep_id"]: r for r in _read(SWEEPS) if r["kind"] == "one-at-a-time"}


@lru_cache(maxsize=None)
def _task_rows() -> tuple:
    return tuple(_read(TASKS))


@lru_cache(maxsize=None)
def _param_rows() -> dict:
    return {(r["param"], r["scope"], r["arm"]): r for r in _read(PARAMS)}


@lru_cache(maxsize=None)
def _assumptions() -> dict:
    return {(r["symbol"], r["scope"]): r for r in _read(ASSUMPTIONS)}


def levels_of(sweep_id: str) -> dict:
    lo, base, hi = (float(x) for x in rows()[sweep_id]["levels_1"].split(";"))
    return {"low": lo, "base": base, "high": hi}


def kind(sweep_id: str) -> str:
    """'global' (a build level), 'task' (moves tasks), 'F', 'P', 'k', 'hR_ratio', 'mu_frac' or 'chi'."""
    p = rows()[sweep_id]["param_1"]
    if p in GLOBAL_LEVELS:
        return "global"
    if p in TASK_FIELDS:
        return "task"
    if p == "F_im":
        return "F"
    if p == "P_ij":
        return "P"
    if p in ("k", "hR_ratio", "mu_frac"):
        return p
    if p == "chi_event":
        return "chi"
    raise ValueError(f"no mapping for OAT param {p!r} ({sweep_id})")


def _matches(r: dict, param: str, scope: str) -> bool:
    d = r["derived_from"]
    if param in ("V_i", "L_i", "phi_i"):
        return d == f"{param} tier {scope}"
    if param == "eH":
        return d == f"eH {scope}"
    if param == "h0":
        return d in (f"h0 {scope}", f"h0 task {scope}")
    if param == "hR":
        return d == f"hR {scope}"
    if param in ("eAI", "A", "cAI"):
        return d == scope or d == f"anchor {scope}"      # anchored e^AI ("... (decision 13)") is its own value
    if param in ("pi", "eA", "kappa"):
        return d == f"{scope.split()[0]} agent"
    return False


def moved_tasks(sweep_id: str) -> dict:
    """{task_id: (base, low, high)} of the tasks a task-scoped row moves (from the task table)."""
    r = rows()[sweep_id]
    tparam, _ = TASK_FIELDS[r["param_1"]]
    out = {}
    for t in _task_rows():
        if t["param"] == tparam and t["arm"] == r["arm_1"] and _matches(t, r["param_1"], r["scope_1"]):
            out[t["task_id"]] = (float(t["base"]), float(t["low"]), float(t["high"]))
    return out


def _derived(tparam: str, rule: str) -> set:
    return {t["task_id"] for t in _task_rows() if t["param"] == tparam and t["derived_from"] == rule}


def _set(arr, idx, new, base, absolute: bool):
    """Write a value: the table's (absolute) or the same relative change on the stand-in (relative)."""
    if absolute:
        arr[idx] = new
    elif base != 0:
        arr[idx] = arr[idx] * (new / base)
    else:
        arr[idx] = arr[idx] + new


def apply(inst, sweep_id: str, level: str, absolute: bool = True):
    """The instance with OAT row `sweep_id` at `level` ("low" or "high"). Global rows are build levels and
    raise here (use `levels_of` / GLOBAL_LEVELS in the instance spec)."""
    if level not in ("low", "high"):
        raise ValueError("an OAT level is 'low' or 'high'")
    r = rows()[sweep_id]
    k_ = kind(sweep_id)
    lv = levels_of(sweep_id)
    new = lv[level]
    pos = {t: i for i, t in enumerate(inst.task_ids)}
    note = {f"lever:oat": f"{sweep_id}:{level}"}
    prov = {**inst.provenance, **note}
    if k_ == "global" or k_ == "chi":
        raise ValueError(f"{sweep_id} is a build level, not an instance change")
    if k_ == "task":
        p = r["param_1"]
        _, field = TASK_FIELDS[p]
        arr = getattr(inst, field).astype(float).copy()
        changes = {}
        for tid, (b, lo, hi) in moved_tasks(sweep_id).items():
            if tid not in pos:
                continue
            i = pos[tid]
            old = arr[i]
            _set(arr, i, {"low": lo, "high": hi}[level], b, absolute)
            changes[i] = (old, arr[i])
        kw = {field: np.rint(arr).astype(int) if field == "V" else arr}
        if p == "h0":                            # the multiples of h0 follow it
            for tparam, fld, rule in (("hR", "hR", "hR_ratio x h0"), ("mu", "mu", "mu_frac x h0")):
                ids = _derived(tparam, rule)
                a = getattr(inst, fld).astype(float).copy()
                for i, (old, now) in changes.items():
                    if inst.task_ids[i] in ids and old > 0:
                        a[i] = a[i] * (now / old)
                kw[fld] = a
        return replace(inst, provenance=prov, **kw)
    if k_ == "hR_ratio":
        ids = _derived("hR", "hR_ratio x h0")
        hR = inst.hR.astype(float).copy()
        for t in ids:
            if t in pos:
                hR[pos[t]] *= new / lv["base"]
        return replace(inst, hR=hR, provenance=prov)
    if k_ == "mu_frac":
        ids = _derived("mu", "mu_frac x h0")
        mu = inst.mu.astype(float).copy()
        for t in ids:
            if t in pos:
                mu[pos[t]] = new * float(inst.h0[pos[t]])
        return replace(inst, mu=mu, provenance=prov)
    if k_ == "k":
        dt = r["scope_1"]
        kb = lv["base"]
        A = _assumptions()
        ob = float(A[("h0_overhead", dt)]["base"]) / 60.0
        rb = float(A[("hR_overhead", dt)]["base"]) / 60.0
        eH, h0, hR, mu = (getattr(inst, f).astype(float).copy() for f in ("eH", "h0", "hR", "mu"))
        for i, d in enumerate(inst.decision_type):
            if d != dt:
                continue
            p_field = 1.0 - (1.0 - eH[i]) ** (1.0 / kb)              # the per-field error behind e_case
            eH[i] = 1.0 - (1.0 - p_field) ** new
            h0_new = new * (h0[i] - ob) / kb + ob                   # k x keying time + overhead
            hR[i] = new * (hR[i] - rb) / kb + rb                    # k x checking time + overhead
            if h0[i] > 0:
                mu[i] *= h0_new / h0[i]
            h0[i] = h0_new
        return replace(inst, eH=eH, h0=h0, hR=hR, mu=mu, provenance=prov)
    if k_ == "F":
        F = inst.F.astype(float).copy()
        cols = F_COLS[r["scope_1"]]
        for m in cols:
            if absolute:
                F[:, m] = new
            else:
                F[:, m] = F[:, m] * (new / lv["base"]) if lv["base"] else F[:, m] + new
        return replace(inst, F=F, provenance=prov)
    if k_ == "P":
        tier = r["scope_1"]
        P = inst.P.astype(float).copy()
        for link in _read(LINKS):
            if link["tier"] != tier:
                continue
            i, j = pos.get(link["from_task"]), pos.get(link["to_task"])
            if i is None or j is None:
                continue
            _set(P, (i, j), new, lv["base"], absolute)
        return replace(inst, P=P, provenance=prov)
    raise ValueError(f"unhandled OAT kind {k_!r}")
