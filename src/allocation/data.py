"""Build an allocation instance from the Stage 4-6 tables (ADR 0020, decisions 4 and 8).

Inputs (public):
  data/calibrated_params/stage6-task-parameters.csv   per task (and per arm for AI parameters)
  data/calibrated_params/stage6-parameters.csv        global, reviewer, design, scenario and tier values
  data/raw/task-catalogue.csv                         tasks, decision types, archetypes, feasible modes
  data/raw/propagation-links.csv                      P_ij links with intensity tiers

Every parameter can be set to its base, low or high value (levels) or to an explicit value (values),
so that the Stage 8-9 sweeps need no new code. The instance records where every value came from.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from . import MODES, NM, M0, M1, M2A, M2B, M3, M4
from .core import Reviewer, escalation_share, fixed_costs, mode_hours, mode_opcost, roc_catch

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT / "data" / "calibrated_params"
RAW = ROOT / "data" / "raw"
TASK_TABLE = CAL / "stage6-task-parameters.csv"
PARAM_TABLE = CAL / "stage6-parameters.csv"
CATALOGUE = RAW / "task-catalogue.csv"
LINKS = RAW / "propagation-links.csv"

ARMS = {"opus": "anthropic/claude-opus-5.5@anthropic",
        "gemini": "google/gemini-3.8-flash@google-ai-studio",
        "luna": "openai/gpt-6-luna@openai"}
JEV = "typesafe/jev-1.13@openrouter"
LEVELS = ("base", "low", "high")

TASK_PARAMS = {"V_i": "V", "L_i": "L", "phi_i": "phi", "q (= eH)": "eH", "h0": "h0", "hR": "hR", "mu": "mu"}
ARM_PARAMS = {"eAI": "eAI", "A": "A", "cAI": "cAI", "pi": "pi", "eA": "eA", "kappa": "kappa"}
STEP_PARAMS = ("eAI", "A", "cAI")          # replaced by Jev's where it ran (ADR 0020, decision 4)
GLOBALS = {  # internal name -> (param, scope) in stage6-parameters.csv
    "beta0": ("beta0", "reviewer"), "s": ("s", "reviewer"), "m": ("m", "reviewer"),
    "rho0": ("rho0", "pool"), "beta_max": ("beta_max", "pool"),
    "var_D": ("var_D", "shared difficulty"), "var_S": ("var_S", "S_A and S_B"),
    "rho_D": ("rho_D", "shared difficulty"), "rho_S": ("rho_S", "model factor"),
    "w": ("w", "all"), "s_pool": ("s_pool", "all"), "rho_max": ("rho_max", "all"),
    "eR": ("e^R_i", "all"), "cR": ("c^R_i", "all"),
    "f_a": ("f_a", "design"), "f_b": ("f_b", "design"), "lam": ("lambda", "design"), "alpha": ("alpha", "design"),
    "r0_v1": ("r0_robustness", "pre-specified reviewer"), "o_v1": ("o_robustness", "pre-specified reviewer"),
    "tau_rules": ("tau_rules", "all tasks"), "tau_AI": ("tau_AI", "all AI tasks"), "tau_0": ("tau_0", "all manual work"),
    "gamma": ("gamma", "exception surge"), "eta": ("eta", "loss increase"),
}
F_TIER = {M0: "M0", M1: "M1", M2A: "M2", M2B: "M2", M3: "M3", M4: "M4"}
FAMILIES = {"classification": ("A2 cn-split",), "company": ("A2 policy-tolerance", "A2 policy-returns")}
CHI_SCOPE = {"classification": "classification rules", "company": "non-customs rules"}


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _level(levels: dict, name: str) -> str:
    lv = levels.get(name, levels.get("*", "base"))
    if lv not in LEVELS:
        raise ValueError(f"level of {name!r} must be one of {LEVELS}, not {lv!r}")
    return lv


@dataclass
class Regime:
    """Scenario v settings for one rule family (the model of article Section 3 and online supplement S1; ADR 0020, decision 6)."""
    family: str
    exposed: np.ndarray        # bool per task
    chi: float
    nu: float
    tau_rules: float
    tau_AI: float
    tau_0: float
    gamma: float
    eta: float
    step_stale: np.ndarray     # AI step error on affected cases, no updated rule in context
    step_upd: np.ndarray       # ... with the updated rule in context
    agent_stale: np.ndarray    # the agent uses the arm's A2 values (same model)
    agent_upd: np.ndarray
    update: str = "full"
    escalation: str = "none"   # "none": stale AI errors not discriminated (t = f); "roc": unchanged ROC
    q_s: int = 200

    @property
    def months(self) -> int:
        return int(np.ceil(max(1.0, self.tau_rules, self.tau_AI, self.tau_0) - 1e-12))

    @property
    def p(self) -> float:
        return self.nu / self.chi if self.chi > 0 else 0.0


@dataclass
class Instance:
    arm: str
    task_ids: list
    decision_type: list
    archetype: list
    V: np.ndarray
    L: np.ndarray
    P: np.ndarray
    phi: np.ndarray
    eH: np.ndarray
    h0: np.ndarray
    hR: np.ndarray
    mu: np.ndarray
    eAI: np.ndarray
    A: np.ndarray
    cAI: np.ndarray
    pi: np.ndarray
    eA: np.ndarray
    kappa: np.ndarray
    eR: np.ndarray
    cR: np.ndarray
    F: np.ndarray
    feasible: np.ndarray
    w: float
    s_pool: float
    rho_max: float
    f_a: float
    f_b: float
    var_D: float
    var_S: float
    lam: float
    alpha: float
    rv: Reviewer
    step_model: list
    agent_model: list
    regime: Regime | None = None
    provenance: dict = field(default_factory=dict)
    rho_D: float = 0.0          # probit factor model (ADR 0015 amendment 2)
    rho_S: float = 0.0
    family: str = "probit"      # "probit" (base) or "gamma" (sensitivity, with mean-matched truncation)

    @property
    def n(self) -> int:
        return len(self.task_ids)

    @cached_property
    def Lt(self) -> np.ndarray:
        """L~ = (I - P)^-1 L (the model of article Section 3 and online supplement S1); requires spectral radius of P below 1."""
        rho = max(abs(np.linalg.eigvals(self.P))) if self.n else 0.0
        if rho >= 1.0:
            raise ValueError(f"spectral radius of P is {rho:.3f} >= 1")
        return np.linalg.solve(np.eye(self.n) - self.P, self.L)

    @cached_property
    def H(self) -> float:
        """Pool hours per period: H = s_pool sum_i V_i h0_i."""
        return float(self.s_pool * np.sum(self.V * self.h0))

    @cached_property
    def roc(self) -> tuple:
        """(t_a, s_a, t_b, s_b) at the base AI error (expected escalation)."""
        t_a, t_b = roc_catch(self.A, self.f_a), roc_catch(self.A, self.f_b)
        return t_a, escalation_share(self.eAI, t_a, self.f_a), t_b, escalation_share(self.eAI, t_b, self.f_b)

    @cached_property
    def hours(self) -> np.ndarray:
        """Pool hours per case in the normal state, shape (n, 6)."""
        _, s_a, _, s_b = self.roc
        return mode_hours(self.h0, self.hR, self.phi, s_a, s_b, self.pi, self.mu)

    @cached_property
    def opcost(self) -> np.ndarray:
        return mode_opcost(self.phi, self.cR, self.cAI, self.kappa)

    @cached_property
    def K(self) -> np.ndarray:
        """K_im = F_im + V_i (c_im + w h_im), plus the expected wages of surge hours under scenario v."""
        K = fixed_costs(self.F, self.V.astype(float), self.opcost, self.w, self.hours)
        if self.regime is not None and self.regime.p > 0:
            from .regime import episode_months
            for mo in episode_months(self):
                K = K + self.regime.p * self.V[:, None] * self.w * (mo.hours - self.hours)
        return K

    def hash(self) -> str:
        """SHA-256 over every parameter value and setting (ADR 0020, decision 8)."""
        def enc(v):
            if isinstance(v, np.ndarray):
                return [repr(float(x)) if v.dtype.kind == "f" else repr(x.item()) for x in v.ravel()] + [list(v.shape)]
            if isinstance(v, Reviewer):
                return enc(vars(v))
            if isinstance(v, Regime):
                return {k: enc(x) for k, x in vars(v).items()}
            if isinstance(v, dict):
                return {k: enc(x) for k, x in sorted(v.items())}
            if isinstance(v, float):
                return repr(v)
            return v
        payload = {k: enc(v) for k, v in vars(self).items() if k != "provenance" and not k.startswith("_")
                   and k not in ("Lt", "H", "roc", "hours", "opcost", "K")}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def build_instance(arm: str, levels: dict | None = None, values: dict | None = None, reviewer: str = "derived",
                   jev: bool = False, regime: dict | None = None, family: str = "probit") -> Instance:
    """The instance of one LLM arm (ADR 0020, decision 4).

    arm: "opus", "gemini", "luna" or a full arm id. levels: {name: "base"|"low"|"high"}, with "*"
    for every parameter not named. values: {name: float, array over tasks, or {task_id: float}}.
    reviewer: "derived" (version 2) or "global" (version 1). jev: Jev's AI step on the tasks where
    it ran. family: the common-factor family, "probit" (base; ADR 0015 amendment 2) or "gamma"
    (sensitivity). regime: None, or {"family": "classification"|"company", "update": "full"|"partial",
    "escalation": "none"|"roc", "q_s": int}; nu is the rule volatility and is required as a value
    for the company family.
    """
    if family not in ("probit", "gamma"):
        raise ValueError("family must be 'probit' or 'gamma'")
    levels, values = dict(levels or {}), dict(values or {})
    arm_id = ARMS.get(arm, arm)
    if arm_id not in ARMS.values():
        raise ValueError(f"unknown arm {arm!r}; the LLM arms are {sorted(ARMS)}")
    cat = _read(CATALOGUE)
    ids = [r["task_id"] for r in cat]
    idx = {t: i for i, t in enumerate(ids)}
    n = len(ids)
    trows = _read(TASK_TABLE)
    prows = _read(PARAM_TABLE)
    prov: dict = {}

    # --- task-level parameters (not per arm)
    arrays: dict = {}
    for param, name in TASK_PARAMS.items():
        lv = _level(levels, name)
        a = np.full(n, np.nan)
        for r in trows:
            if r["param"] == param and r["arm"] == "":
                a[idx[r["task_id"]]] = float(r[lv])
        arrays[name] = a
        prov[name] = f"stage6-task-parameters.csv:{param}:{lv}"
    # --- AI parameters of the arm (never pooled), Jev's AI step where it ran
    step_model = [arm_id] * n
    for param, name in ARM_PARAMS.items():
        lv = _level(levels, name)
        a = np.full(n, np.nan)
        for r in trows:
            if r["param"] == param and r["arm"] == arm_id:
                a[idx[r["task_id"]]] = float(r[lv])
        if jev and param in STEP_PARAMS:
            for r in trows:
                if r["param"] == param and r["arm"] == JEV:
                    a[idx[r["task_id"]]] = float(r[lv])
        arrays[name] = a
        prov[name] = f"stage6-task-parameters.csv:{param}:{arm_id}:{lv}" + (" (Jev step where it ran)" if jev and param in STEP_PARAMS else "")
    if jev:
        for r in trows:
            if r["param"] == "eAI" and r["arm"] == JEV:
                step_model[idx[r["task_id"]]] = JEV
    agent_model = [arm_id] * n
    # --- feasible modes (catalogue; the task table carries the same list)
    feasible = np.zeros((n, NM), dtype=bool)
    for r in cat:
        for m in r["feasible_modes"].split():
            feasible[idx[r["task_id"]], MODES.index(m)] = True
    prov["feasible"] = "task-catalogue.csv:feasible_modes"
    # --- globals
    pidx = {(r["param"], r["scope"]): r for r in prows}
    g: dict = {}
    for name, key in GLOBALS.items():
        lv = _level(levels, name)
        g[name] = float(pidx[key][lv])
        prov[name] = f"stage6-parameters.csv:{key[0]}:{key[1]}:{lv}"
    # --- fixed costs by mode tier, propagation tiers
    lvF = _level(levels, "F")
    F = np.zeros((n, NM))
    for m, tier in F_TIER.items():
        F[:, m] = float(pidx[("F_im", tier)][lvF])
    prov["F"] = f"stage6-parameters.csv:F_im:tier:{lvF}"
    lvP = _level(levels, "P")
    P = np.zeros((n, n))
    for r in _read(LINKS):
        P[idx[r["from_task"]], idx[r["to_task"]]] = float(pidx[("P_ij", r["tier"])][lvP])
    prov["P"] = f"propagation-links.csv + stage6-parameters.csv:P_ij:tier:{lvP}"

    # --- explicit values override
    def override(name, current):
        v = values[name]
        if isinstance(v, dict):
            out = np.array(current, dtype=float, copy=True)
            for t, x in v.items():
                out[idx[t]] = float(x)
            return out
        if np.ndim(v) == 0:
            return np.full(n, float(v)) if np.ndim(current) == 1 else float(v)
        return np.asarray(v, dtype=float).copy()

    for name in list(values):
        if name in arrays:
            arrays[name] = override(name, arrays[name])
        elif name in g:
            g[name] = float(values[name])
        elif name == "F":
            F = np.asarray(values[name], dtype=float).copy()
        elif name == "P":
            P = np.asarray(values[name], dtype=float).copy()
        elif name in ("nu", "chi"):
            continue
        else:
            raise ValueError(f"unknown parameter {name!r}")
        if name not in ("nu", "chi"):
            prov[name] = "value"

    missing = [nm for nm, a in arrays.items() if np.isnan(a).any()]
    if missing:
        raise ValueError(f"missing values for {missing}")
    V = np.rint(arrays["V"]).astype(int)

    rv = Reviewer(version=reviewer, beta0=g["beta0"], s=g["s"], beta_max=g["beta_max"], rho0=g["rho0"], m=g["m"],
                  r0=g["r0_v1"], o=g["o_v1"])
    inst = Instance(arm=arm_id, task_ids=ids, decision_type=[r["decision_type"] for r in cat],
                    archetype=[r["archetype"] for r in cat], V=V, L=arrays["L"], P=P, phi=arrays["phi"],
                    eH=arrays["eH"], h0=arrays["h0"], hR=arrays["hR"], mu=arrays["mu"], eAI=arrays["eAI"],
                    A=arrays["A"], cAI=arrays["cAI"], pi=arrays["pi"], eA=arrays["eA"], kappa=arrays["kappa"],
                    eR=np.full(n, g["eR"]), cR=np.full(n, g["cR"]), F=F, feasible=feasible, w=g["w"],
                    s_pool=g["s_pool"], rho_max=g["rho_max"], f_a=g["f_a"], f_b=g["f_b"], var_D=g["var_D"],
                    var_S=g["var_S"], lam=g["lam"], alpha=g["alpha"], rv=rv, step_model=step_model,
                    agent_model=agent_model, provenance=prov, rho_D=g["rho_D"], rho_S=g["rho_S"], family=family)

    if regime is not None:
        inst.regime = _build_regime(regime, inst, trows, pidx, levels, values, idx, arm_id, jev, g)
    return inst


def _build_regime(cfg, inst, trows, pidx, levels, values, idx, arm_id, jev, g) -> Regime:
    fam = cfg["family"]
    if fam not in FAMILIES:
        raise ValueError(f"family must be one of {sorted(FAMILIES)}")
    update = cfg.get("update", "full")
    n = inst.n
    exposed = np.zeros(n, dtype=bool)
    vals = {}
    for r in trows:
        if r["param"].startswith("eAI_regime_") and r["derived_from"] in FAMILIES[fam]:
            exposed[idx[r["task_id"]]] = True
            vals[(r["task_id"], r["arm"], r["param"].split("_")[-1])] = float(r["base"])

    def table(model, cond):
        out = np.zeros(n)
        for t in np.array(inst.task_ids)[exposed]:
            out[idx[t]] = vals[(t, model, cond)]
        return out

    agent_stale, agent_upd = table(arm_id, "none"), table(arm_id, update)
    step_stale, step_upd = agent_stale.copy(), agent_upd.copy()
    if jev:
        for i in np.flatnonzero(exposed):
            t = inst.task_ids[i]
            if inst.step_model[i] == JEV and (t, JEV, "none") in vals:
                step_stale[i], step_upd[i] = vals[(t, JEV, "none")], vals[(t, JEV, update)]
    lv = _level(levels, "chi")
    chi = float(values.get("chi", pidx[("chi_event", CHI_SCOPE[fam])][lv]))
    inst.provenance["chi"] = "value" if "chi" in values else f"stage6-parameters.csv:chi_event:{CHI_SCOPE[fam]}:{lv}"
    if "nu" in values:
        nu = float(values["nu"])
        inst.provenance["nu"] = "value"
    elif fam == "classification":
        lvn = _level(levels, "nu")
        nu = float(pidx[("rule_volatility", "classification rules")][lvn])
        inst.provenance["nu"] = f"stage6-parameters.csv:rule_volatility:classification rules:{lvn}"
    else:
        raise ValueError("the company family has no measured rule volatility; give values['nu']")
    if cfg.get("escalation", "none") not in ("none", "roc"):
        raise ValueError("escalation must be 'none' or 'roc'")
    reg = Regime(family=fam, exposed=exposed, chi=chi, nu=nu, tau_rules=g["tau_rules"], tau_AI=g["tau_AI"],
                 tau_0=g["tau_0"], gamma=g["gamma"], eta=g["eta"], step_stale=step_stale, step_upd=step_upd,
                 agent_stale=agent_stale, agent_upd=agent_upd, update=update,
                 escalation=cfg.get("escalation", "none"), q_s=int(cfg.get("q_s", 200)))
    if reg.months * reg.p > 1.0:
        raise ValueError(f"episode months x p = {reg.months * reg.p:.3f} > 1")
    return reg
