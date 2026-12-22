"""The cells of the Stage 9 design (ADR 0022; docs/experiments.md).

An `InstanceSpec` says how to build a planning instance (a call of `allocation.data.build_instance` and an
ordered list of levers); a `SimSpec` the simulator's configuration; a `Cell` a planning instance, the truth
the plans are judged on, the policies, the scenarios and the replication key (R_A, R_B or R_C, fixed by the
seed rule, decision 11). A group is (cell, policy, scenario); its replications use the seeds SEED0 + r.

Plan-level cells (the stability check, the mode map, the P-v map) have no scenarios: their plans are the
result. Nothing here plans or simulates: it reads only the input tables.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from allocation.data import ARMS, CAL, build_instance
from allocation.policies import POLICY_NAMES

from . import levers, oat

ROOT = Path(__file__).resolve().parents[2]
DESIGN_DIR = ROOT / "data" / "experiments"
SWEEPS = CAL / "stage6-sweeps.csv"
S_ROWS = ROOT / "data" / "raw" / "stage8-assumptions.csv"

LLM_ARMS = ("opus", "gemini", "luna")
SEED0 = 100001                       # replication r uses SEED0 + r (decision 13)
LHS_SEED, PILOT_LHS_SEED = 20261121, 20261122
LHS_POINTS, PILOT_POINTS = 128, 8
CLASSIFICATION = (("family", "classification"),)
SCENARIOS_A = (("baseline", True), ("demand_shock", True), ("ai_drift", True), ("shortage", True),
               ("regime", True), ("regime", False))          # the last is the H4 pair: surge off
BASELINE, REGIME = (("baseline", True),), (("regime", True),)
CORE = ("P3", "P4", "P5", "P6", "P7", "P8")
LAYER_C_POLICIES = ("P6", "P6-n", "P7", "P7-d", "P7-p", "P8", "P8-c")
GRID5_POLICIES = ("P2", "P5-r", "P6", "P8")
NU_GRID = (0.001, 0.002, 0.004, 0.008, 0.015, 0.03)        # company rules, per month, at chi = 0.1 (decision 8)
A_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)    # AI-accuracy multiplier (decision 5)
POOL_LEVELS = (0.25, 0.35, 0.90)                           # s_pool of the mode map
LAYER_C_RANGES = (("s_pool", 0.25, 0.90), ("P_scale", 0.5, 1.75), ("rho_D", 0.0, 0.806758),
                  ("beta0", 0.0, 0.632), ("k", 0.0, 1.0))
VAR_D_RANGE = (0.0, 1.33418)                               # replaces rho_D under the Gamma family (decision 5)
COMPANY_CHI = 0.1                                          # base chi of the non-customs rules
S_SCENARIO = {"S31": ("ai_drift",), "S32": ("ai_drift",), "S33": ("demand_shock",),
              "S34": ("demand_shock", "shortage"), "S35": ("shortage",)}
S_HIGH_ONLY = ("S20", "S40")                               # base = low = 0
REPLAN_SWITCHES = ()                                       # simulator switches never re-plan (decision 2)


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _t(d: dict | None) -> tuple:
    return tuple(sorted((d or {}).items()))


@dataclass(frozen=True)
class InstanceSpec:
    arm: str
    levels: tuple = ()
    values: tuple = ()
    reviewer: str = "derived"
    family: str = "probit"
    regime: tuple | None = CLASSIFICATION
    jev: bool = False
    levers: tuple = ()

    def key(self) -> str:
        return _h(asdict(self))

    def with_(self, **kw) -> "InstanceSpec":
        return replace(self, **kw)


@dataclass(frozen=True)
class SimSpec:
    levels: tuple = ()
    values: tuple = ()
    switches: tuple = ()

    def key(self) -> str:
        return _h(asdict(self))

    def config(self):
        from simulation.config import build_config
        return build_config(levels=dict(self.levels), values=dict(self.values), **dict(self.switches))


@dataclass(frozen=True)
class Cell:
    layer: str
    label: str
    arm: str
    spec: InstanceSpec                       # the planning instance
    sim: SimSpec = SimSpec()
    policies: tuple = CORE
    scenarios: tuple = BASELINE              # () for plan-level cells
    rkey: str = "A"
    truth: tuple = ("nominal",)              # ("nominal",) or ("perturb", dependence)
    plan_kw: tuple = ()
    extra: tuple = ()                        # ("single_firm", ids) for the single-firm portfolio
    plan_q: int = 1000
    plan_seed: int = 1

    def key(self) -> str:
        return _h(dict(layer=self.layer, spec=asdict(self.spec), sim=asdict(self.sim), truth=self.truth,
                       plan_kw=self.plan_kw, extra=self.extra, plan_q=self.plan_q, plan_seed=self.plan_seed))

    @property
    def plan_level(self) -> bool:
        return not self.scenarios


# ---- building ------------------------------------------------------------------------------------------
def build(spec: InstanceSpec, builder=None):
    """The planning instance of a spec. builder: `build_instance` (default) or a synthetic stand-in with the
    same signature (smoke tests, the dress rehearsal)."""
    b = builder or build_instance
    absolute = b is build_instance
    regime = dict(spec.regime) if spec.regime is not None else None
    kw = dict(levels=dict(spec.levels), values=dict(spec.values), reviewer=spec.reviewer, jev=spec.jev,
              regime=regime, family=spec.family)
    inst = b(spec.arm, **kw)
    for name, arg in spec.levers:
        if name == "P_scale":
            inst = levers.scale_P(inst, arg)
        elif name == "k":
            inst = levers.disperse_eai(inst, arg)
        elif name == "ai_accuracy":
            a, lifted = arg
            high = None
            if lifted:
                lv = dict(spec.levels)
                lv.update(eAI="high", eA="high")
                high = b(spec.arm, **{**kw, "levels": lv})
            inst = levers.ai_accuracy(inst, a, high)
        elif name == "doc_m":
            inst = levers.doc_checked_m(inst)
        elif name == "lift_m4":
            inst = levers.lift_m4(inst)
        elif name == "subset":
            inst = levers.subset(inst, list(arg))
        elif name == "oat":
            sid, level = arg
            inst = oat.apply(inst, sid, level, absolute=absolute)
        else:
            raise ValueError(f"unknown lever {name!r}")
    return inst


def seeds(R: int) -> list[int]:
    return [SEED0 + r for r in range(int(R))]


# ---- Layer C design ----------------------------------------------------------------------------------
def lhs(n: int, seed: int) -> np.ndarray:
    """A Latin hypercube of n points in [0, 1)^5 (scipy's random-cd optimisation; decision 5, D2)."""
    from scipy.stats import qmc
    return qmc.LatinHypercube(d=len(LAYER_C_RANGES), optimization="random-cd", seed=seed).random(n)


def scale_points(u: np.ndarray, family: str = "probit") -> list[dict]:
    out = []
    for row in u:
        pt = {}
        for (name, lo, hi), x in zip(LAYER_C_RANGES, row):
            if name == "rho_D" and family == "gamma":
                name, lo, hi = "var_D", *VAR_D_RANGE
            pt[name] = float(lo + x * (hi - lo))
        out.append(pt)
    return out


def design_quality(u: np.ndarray) -> dict:
    from scipy.spatial.distance import pdist
    from scipy.stats import qmc
    return dict(min_distance=float(pdist(u).min()), centered_discrepancy=float(qmc.discrepancy(u, method="CD")))


def write_layer_c_design(out_dir: Path = DESIGN_DIR) -> list[Path]:
    """Save the Layer C design and the pilot's 8 points, with their quality, before any run (decision 5)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, n, seed in (("stage9-layer-c-design.csv", LHS_POINTS, LHS_SEED),
                          ("stage9-pilot-c-design.csv", PILOT_POINTS, PILOT_LHS_SEED)):
        u = lhs(n, seed)
        q = design_quality(u)
        pts = scale_points(u)
        p = out_dir / name
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(f"# ADR 0022 decision 5: scipy.stats.qmc.LatinHypercube(d=5, optimization='random-cd', seed={seed})"
                    f".random({n}); min_distance={q['min_distance']:.6f}; centered_discrepancy="
                    f"{q['centered_discrepancy']:.6f}; under the Gamma family var_D in [0, 1.33418] replaces rho_D at "
                    f"the same quantile\n")
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["point"] + [n_ for n_, _, _ in LAYER_C_RANGES] + [f"u_{n_}" for n_, _, _ in LAYER_C_RANGES])
            for i, (pt, row) in enumerate(zip(pts, u)):
                w.writerow([i] + [repr(pt[n_]) for n_, _, _ in LAYER_C_RANGES] + [repr(float(x)) for x in row])
        paths.append(p)
    return paths


def _c_spec(arm: str, pt: dict, reviewer="derived", family="probit") -> InstanceSpec:
    vals = {"s_pool": pt["s_pool"], "beta0": pt["beta0"]}
    vals["var_D" if family == "gamma" else "rho_D"] = pt["var_D" if family == "gamma" else "rho_D"]
    return InstanceSpec(arm, values=_t(vals), reviewer=reviewer, family=family,
                        levers=(("P_scale", pt["P_scale"]), ("k", pt["k"])))


# ---- layers ------------------------------------------------------------------------------------------
def base_spec(arm: str, reviewer="derived", family="probit") -> InstanceSpec:
    return InstanceSpec(arm, reviewer=reviewer, family=family)


def layer_a(arms=LLM_ARMS, reviewer="derived", family="probit", layer="A", scenarios=SCENARIOS_A) -> list[Cell]:
    return [Cell(layer, f"{arm}:base", arm, base_spec(arm, reviewer, family), policies=POLICY_NAMES,
                 scenarios=scenarios, rkey="A") for arm in arms]


def layer_b(arms=LLM_ARMS, layer="B", independent_scenarios=SCENARIOS_A, comonotone=True) -> list[Cell]:
    out = []
    for arm in arms:
        out.append(Cell(layer, f"{arm}:independent", arm, base_spec(arm), policies=POLICY_NAMES + ("oracle",),
                        scenarios=independent_scenarios, rkey="B", truth=("perturb", "independent")))
        if comonotone:
            out.append(Cell(layer, f"{arm}:class", arm, base_spec(arm), policies=POLICY_NAMES + ("oracle",),
                            scenarios=BASELINE + REGIME, rkey="B", truth=("perturb", "class")))
    return out


def layer_c(arms=LLM_ARMS, reviewer="derived", family="probit", layer="C", n=LHS_POINTS, seed=LHS_SEED) -> list[Cell]:
    pts = scale_points(lhs(n, seed), family)
    return [Cell(layer, f"{arm}:point{i:03d}", arm, _c_spec(arm, pt, reviewer, family), policies=LAYER_C_POLICIES,
                 scenarios=BASELINE, rkey="C") for arm in arms for i, pt in enumerate(pts)]


def _sweep_rows(prefix: str) -> list[dict]:
    with open(SWEEPS, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["sweep_id"].startswith(prefix)]


GRID_LEVER = {"P_scale": "lever", "chi_event": "chi", "tau_AI": "level_value"}


def grids(arms=LLM_ARMS) -> list[Cell]:
    out = []
    for r in _sweep_rows("GRID-"):
        g = r["sweep_id"]
        a_vals = [float(x) for x in r["levels_1"].split(";")]
        b_vals = [float(x) for x in r["levels_2"].split(";")]
        for arm in arms:
            for i, a in enumerate(a_vals):
                for j, b in enumerate(b_vals):
                    vals, lev = {}, ()
                    for p, v in ((r["param_1"], a), (r["param_2"], b)):
                        if p == "P_scale":
                            lev = (("P_scale", v),)
                        elif p == "chi_event":
                            vals["chi"] = v
                        else:
                            vals[p] = v
                    spec = InstanceSpec(arm, values=_t(vals), levers=lev)
                    if g == "GRID-5":
                        out.append(Cell("grids", f"{g}:{arm}:{i}{j}", arm, spec, policies=GRID5_POLICIES,
                                        scenarios=REGIME, rkey="C"))
                    else:
                        out.append(Cell("grids", f"{g}:{arm}:{i}{j}", arm, spec, policies=LAYER_C_POLICIES,
                                        scenarios=BASELINE, rkey="C"))
    return out


def robustness(arms=LLM_ARMS, n=LHS_POINTS) -> list[Cell]:
    out = []
    for tag, kw in (("v1", dict(reviewer="global")), ("gamma", dict(family="gamma"))):
        out += layer_a(arms, layer=f"robust-{tag}-A", **kw)
        out += layer_c(arms, layer=f"robust-{tag}-C", n=n, **kw)
    return out


def sensitivity(arms=LLM_ARMS) -> list[Cell]:
    """The 13 cases of decision 8, at baseline and in the regime change (cases 9 and 11: regime only)."""
    out = []
    both = BASELINE + REGIME
    for arm in arms:
        b = base_spec(arm)
        cases = [
            ("01-untruncated", b, SimSpec(values=_t({"orders_truncated": 0.0})), both, ()),
            ("02-lost-sales", b, SimSpec(values=_t({"e1_backorders": 0.0})), both, ()),
            ("03-priority-queue", b, SimSpec(switches=_t({"priority_queue": True})), both, ()),
            ("04-S20-high", b, SimSpec(levels=_t({"delay_cost_share": "high"})), both, ()),
            ("05-S40-high", b, SimSpec(levels=_t({"factor_persistence": "high"})), both, ()),
            ("06-physical-at-L", b, SimSpec(switches=_t({"physical_at_L": True})), both, ()),
            ("07-human-D", b, SimSpec(switches=_t({"human_D": True})), both, _t({"human_D": True})),
            ("08-interception", b, SimSpec(switches=_t({"interception": True})), both, ()),
            ("09-random-regime", b, SimSpec(switches=_t({"random_regime": True})), REGIME, ()),
            ("10-all-high", b.with_(levels=_t({"*": "high"})), SimSpec(), both, ()),
            ("11a-roc", b.with_(regime=_t({"family": "classification", "escalation": "roc"})), SimSpec(), REGIME, ()),
            ("11b-partial", b.with_(regime=_t({"family": "classification", "update": "partial"})), SimSpec(),
             REGIME, ()),
        ] + [
            (f"11c-company-nu{nu}", b.with_(regime=_t({"family": "company"}), values=_t({"nu": nu})), SimSpec(),
             REGIME, ()) for nu in NU_GRID
        ] + [
            ("12-doc-m", b.with_(levers=(("doc_m", None),)), SimSpec(), both, ()),
            ("13-manual-load", b, SimSpec(switches=_t({"manual_load": True})), both, ()),
        ]
        for label, spec, sim, scen, pkw in cases:
            out.append(Cell("sensitivity", f"{label}:{arm}", arm, spec, sim=sim, policies=CORE, scenarios=scen,
                            rkey="A", plan_kw=pkw))
    return out


def oat_cells(arms=LLM_ARMS) -> list[Cell]:
    """The 206 Stage 6 OAT rows at low and high (decision 9), the 32 ranged S rows, routed by family, reviewer,
    regime and scenario as decision 9 and the review (item 19) state."""
    out = []
    arm_of = {v: k for k, v in ARMS.items()}
    for sid, r in oat.rows().items():
        if sid in oat.ALIASES:
            continue                                     # chi_window: the instance of rule volatility
        if r["arm_1"]:
            if r["arm_1"] == "typesafe/jev-1.13@openrouter":
                run_arms, jev = arms, True
            else:
                run_arms, jev = [arm_of[r["arm_1"]]], False
        else:
            run_arms, jev = arms, False
        family = "gamma" if sid in oat.GAMMA_ONLY else "probit"
        reviewer = "global" if r["param_1"] in oat.GLOBAL_REVIEWER else "derived"
        scen = BASELINE + REGIME if sid in oat.REGIME_ROWS else BASELINE
        k_ = oat.kind(sid)
        for arm in run_arms:
            for level in ("low", "high"):
                base = InstanceSpec(arm, reviewer=reviewer, family=family, jev=jev)
                if k_ == "global":
                    spec = base.with_(levels=_t({oat.GLOBAL_LEVELS[r["param_1"]]: level}))
                elif k_ == "chi":
                    if r["scope_1"] == "classification rules":
                        spec = base.with_(levels=_t({"chi": level}))
                    else:   # the company rules: at the measured classification nu (no nu of its own)
                        nu = float(oat._param_rows()[("rule_volatility", "classification rules", "")]["base"])
                        spec = base.with_(regime=_t({"family": "company"}),
                                          values=_t({"nu": nu, "chi": oat.levels_of(sid)[level]}))
                else:
                    spec = base.with_(levers=(("oat", (sid, level)),))
                out.append(Cell("oat", f"{sid}:{level}:{arm}", arm, spec, policies=("P6", "P8"), scenarios=scen,
                                rkey="C"))
    # the simulator's S rows with a range: base plans, simulation only (the MILP does not see them)
    with open(S_ROWS, encoding="utf-8") as f:
        srows = [r for r in csv.DictReader(f) if r["low"] != r["high"]]
    for r in srows:
        sid, sym = r["id"], r["symbol"]
        scen = tuple((s, True) for s in S_SCENARIO[sid]) if sid in S_SCENARIO else BASELINE
        lv = ("high",) if sid in S_HIGH_ONLY else ("low", "high")
        for arm in arms:
            for level in lv:
                out.append(Cell("oat", f"{sid}:{level}:{arm}", arm, base_spec(arm),
                                sim=SimSpec(levels=_t({sym: level})), policies=("P6", "P8"), scenarios=scen,
                                rkey="C"))
    return out


def added(arms=LLM_ARMS) -> list[Cell]:
    out = []
    from allocation.data import CATALOGUE
    with open(CATALOGUE, encoding="utf-8") as f:
        e3 = tuple(r["task_id"] for r in csv.DictReader(f) if r["task_id"].startswith("E3-"))
    for arm in arms:
        b = base_spec(arm)
        out.append(Cell("added", f"single-firm:{arm}", arm, b.with_(levers=(("subset", e3),)), policies=CORE,
                        scenarios=BASELINE + REGIME, rkey="A", extra=("single_firm", e3)))
        out.append(Cell("added", f"lift-m4:{arm}", arm, b.with_(levers=(("lift_m4", None),)), policies=CORE,
                        scenarios=BASELINE + REGIME, rkey="A"))
        out.append(Cell("added", f"jev:{arm}", arm, b.with_(jev=True), policies=CORE, scenarios=BASELINE + REGIME,
                        rkey="A"))
    return out


def pilot(arms=LLM_ARMS) -> list[Cell]:
    out = [replace(c, layer="pilot-A") for c in layer_a(arms)]
    out += [replace(c, layer="pilot-B") for c in layer_b(arms, independent_scenarios=BASELINE + REGIME,
                                                          comonotone=False)]
    out += [replace(c, layer="pilot-C") for c in layer_c(arms, n=PILOT_POINTS, seed=PILOT_LHS_SEED)]
    return out


def stability(arms=LLM_ARMS) -> list[Cell]:
    """Plan level: q = 2,000 with seed 1, and planning seeds 1-5 at q = 1,000 (decision 2)."""
    out = []
    for arm in arms:
        out.append(Cell("stability", f"{arm}:q2000", arm, base_spec(arm), policies=POLICY_NAMES, scenarios=(),
                        plan_q=2000, plan_seed=1))
        for s in range(1, 6):
            out.append(Cell("stability", f"{arm}:seed{s}", arm, base_spec(arm), policies=POLICY_NAMES, scenarios=(),
                            plan_q=1000, plan_seed=s))
    return out


def mode_map(arms=LLM_ARMS) -> list[Cell]:
    out = []
    for arm in arms:
        for pool in POOL_LEVELS:
            for lifted in (False, True):
                for a in A_GRID:
                    spec = InstanceSpec(arm, values=_t({"s_pool": pool}), levers=(("ai_accuracy", (a, lifted)),))
                    out.append(Cell("modemap", f"{arm}:pool{pool}:{'lifted' if lifted else 'measured'}:a{a}", arm,
                                    spec, policies=("P6", "P8"), scenarios=()))
    return out


def pv_map(arms=LLM_ARMS) -> list[Cell]:
    out = []
    for arm in arms:
        for fam in ("classification", "company"):
            for nu in NU_GRID:
                for a in A_GRID:
                    vals = {"nu": nu} if fam == "classification" else {"nu": nu, "chi": COMPANY_CHI}
                    spec = InstanceSpec(arm, values=_t(vals), regime=_t({"family": fam}),
                                        levers=(("ai_accuracy", (a, False)),))
                    out.append(Cell("pvmap", f"{arm}:{fam}:nu{nu}:a{a}", arm, spec, policies=("P6", "P8"),
                                    scenarios=()))
    return out


def posthoc_a_lifted(arms=LLM_ARMS) -> list[Cell]:
    """Post hoc R1 (ADR 0027, decision 2): Layer A at baseline and in the regime change, under the ceiling-lifted
    calibration (every AI-step and agent rate measured at zero at its Stage 6 high value; planner and truth)."""
    return [Cell("posthoc-A-lifted", f"{arm}:lifted", arm,
                 base_spec(arm).with_(levers=(("ai_accuracy", (1.0, True)),)), policies=POLICY_NAMES,
                 scenarios=BASELINE + REGIME, rkey="A") for arm in arms]


HOLD_EA = "+hold:eA"


def posthoc_b_hold_ea(arms=LLM_ARMS) -> list[Cell]:
    """Post hoc R2 (ADR 0027, decision 3): Layer B at baseline and in the regime change, both designs, with every
    true value drawn as in Layer B and the agent error reset to its nominal value."""
    out = []
    for arm in arms:
        for dep in ("independent", "class"):
            out.append(Cell("posthoc-B-holdeA", f"{arm}:{dep}{HOLD_EA}", arm, base_spec(arm),
                            policies=POLICY_NAMES + ("oracle",), scenarios=BASELINE + REGIME, rkey="B",
                            truth=("perturb", dep + HOLD_EA)))
    return out


REVIEWER_M = (0.0, 0.5)                                   # ADR 0029, run C: below the model's psi >= 1, on purpose
TAIL_VARIANTS = (("lam", 0.0), ("lam", 0.5), ("lam", 2.0), ("lam", 4.0), ("alpha", 0.90), ("alpha", 0.99))


def posthoc_c_reviewer(arms=LLM_ARMS) -> list[Cell]:
    """Sensitivity run C (ADR 0029, decision 2): a complementary reviewer, hardness m in REVIEWER_M, at baseline,
    with P4, P6 and P8 and the seeds of Layer A."""
    return [Cell("posthoc-C-reviewer", f"{arm}:m{m:g}", arm, base_spec(arm).with_(values=_t({"m": m})),
                 policies=("P4", "P6", "P8"), scenarios=BASELINE, rkey="A") for arm in arms for m in REVIEWER_M]


def posthoc_d_tail(arms=LLM_ARMS) -> list[Cell]:
    """Sensitivity run D (ADR 0029, decision 3): the tail weight lambda and level alpha, one at a time, at baseline,
    with P6 and P8 and the seeds of Layer A; each variant is planned and evaluated with its own lambda and alpha."""
    return [Cell("posthoc-D-tail", f"{arm}:{name}{v:g}", arm, base_spec(arm).with_(values=_t({name: v})),
                 policies=("P6", "P8"), scenarios=BASELINE, rkey="A") for arm in arms for name, v in TAIL_VARIANTS]


LAYERS = {
    "pilot": pilot, "A": layer_a, "B": layer_b, "C": layer_c, "grids": grids, "robustness": robustness,
    "sensitivity": sensitivity, "oat": oat_cells, "added": added, "stability": stability, "modemap": mode_map,
    "pvmap": pv_map, "posthoc-A-lifted": posthoc_a_lifted, "posthoc-B-holdeA": posthoc_b_hold_ea,
    "posthoc-C-reviewer": posthoc_c_reviewer, "posthoc-D-tail": posthoc_d_tail,
}
PRESPECIFIED = ("pilot", "A", "B", "C", "grids", "robustness", "sensitivity", "oat", "added", "stability",
                "modemap", "pvmap")          # the layers of ADR 0022; "all" runs only these


def cells(layer: str, arms=LLM_ARMS) -> list[Cell]:
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer!r}; the layers are {sorted(LAYERS)}")
    return LAYERS[layer](arms)


def count_groups(cs: list[Cell]) -> dict:
    """Groups (cell x policy x scenario) and plan jobs of a list of cells."""
    sim = sum(len(c.policies) * len(c.scenarios) for c in cs if not c.plan_level)
    return dict(cells=len(cs), groups=sim, plan_cells=sum(1 for c in cs if c.plan_level))
