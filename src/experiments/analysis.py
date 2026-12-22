"""The Stage 9 analysis, written and frozen before any calibrated result (ADR 0022, decisions 1-10; CLAUDE.md
§9). Stage 10 runs it unchanged on the stored replications.

Every table is a list of dict rows (written as CSV by scripts/analyze.py). The work goes cell by cell, so that
the bootstrap vectors of one comparison are dropped before the next. Instances are rebuilt from the specs (the
input tables only); plans come from the plan cache; replications from the store.

Tables:
- groups        J_sim per group and basis, with its BCa interval;
- paired        (J(P8) - J(b)) / J(P6) per benchmark b, cell, scenario and basis, classified against +-1%
                (decision 3); G = (J(P6) - J(P8)) / J(P6); P6 against P6-n;
- criteria      the RQ3 criteria, P8 against the core benchmarks (descriptive);
- notwin        counts of better / equivalent / inconclusive / worse over every comparison (decision 3);
- ranking       policies ranked by J per arm, scenario and basis (Layers A and B);
- h4            the relative increase of every policy under the regime change, with rank intervals;
- points        the Layer C point table per variant;
- hypotheses    every part of H1-H5 per variant, arm and basis, with Holm (decisions 1 and 6);
- verdicts      supported (all arms, both bases) and robust (every variant) per hypothesis (decision 7);
- boundary      the boundary condition of ADR 0013 contribution 2 (decision 6, H3);
- rq2, rq1      the externality shares and the mode map;
- layer_b       regret against the oracle, P8 against P6, comonotone against independent;
- grids, tornado, lift_m4, stability, modemap, pvmap.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from allocation import M0, M1, M2A, M2B, M3, M4, MODES
from allocation.core import delta, reviewer_r_o, roc_catch

from . import design, levers, stats
from .design import CORE, NU_GRID
from .plans import PlanCache
from .store import Store

BASES = ("base", "L")
VARIANTS = {"main": ("A", "C"), "v1": ("robust-v1-A", "robust-v1-C"), "gamma": ("robust-gamma-A", "robust-gamma-C")}
HYPS = ("H1", "H2", "H3", "H4", "H5")
ABLATIONS = {"P7-d": "dilution", "P7-p": "propagation", "P8-c": "correlation", "P7": "tail aversion"}
POOL_FREE = (M1, M2A, M2B, M4)
CHARACTERISTICS = ("V", "Lt", "m", "eAI", "eH", "A", "phi", "h0")
CRITERIA = (("mean_cost", "lower"), ("cvar_cost", "lower"), ("fill", "higher"), ("omega2", "lower"),
            ("eb_omega2", "lower"), ("pool_hours", "lower"), ("escalations", "lower"))
# The error-caused bullwhip is itself a difference of omega and can be 0, so a relative difference is undefined:
# it is compared as P8 minus the benchmark in omega units, against the same +-0.01 region. The other criteria are
# relative differences (P8 - b) / |b| (NaN where b is 0).
ABSOLUTE = ("eb_omega2",)


# ---- loading ------------------------------------------------------------------------------------------------
class Data:
    """The store, the cells of the design and the plan cache of one analysis."""

    def __init__(self, root, arms=design.LLM_ARMS, builder=None, B: int = stats.B_REPORT, plan_q: int | None = None):
        """plan_q: the runner's planning-q override (smoke and dress runs only; None for the real runs)."""
        self.store = Store(root)
        self.cache = PlanCache(self.store.root / "raw" / "plans")
        self.arms, self.builder, self.B, self.plan_q = tuple(arms), builder, B, plan_q
        self._cells: dict = {}
        self._rows: dict = {}
        self._inst: dict = {}

    def cells(self, layer: str) -> dict:
        if layer not in self._cells:
            base = layer.split("-")[0] if layer.startswith("pilot") else layer
            if layer.startswith("robust-"):
                cs = [c for c in design.cells("robustness", self.arms) if c.layer == layer]
            elif layer.startswith("pilot"):
                cs = [c for c in design.cells("pilot", self.arms) if c.layer == layer]
            else:
                cs = design.cells(base, self.arms)
            self._cells[layer] = {c.key(): c for c in cs}
        return self._cells[layer]

    def rows(self, layer: str) -> dict:
        """The last row of every group of a layer."""
        if layer not in self._rows:
            last = {}
            for r in self.store.rows(layer):
                last[(r["cell"], r["policy"], r["scenario"])] = r
            self._rows[layer] = last
        return self._rows[layer]

    def group(self, layer: str, cell: str, policy: str, scen: str):
        r = self.rows(layer).get((cell, policy, scen))
        if r is None or r["status"] != "done" or not r.get("file"):
            return None
        return self.store.load_group(self.store.root / r["file"])

    def instance(self, spec):
        k = spec.key()
        if k not in self._inst:
            if len(self._inst) > 256:
                self._inst.clear()
            self._inst[k] = design.build(spec, builder=self.builder)
        return self._inst[k]

    def plans(self, cell) -> dict:
        inst = self.instance(cell.spec)
        return self.cache.load(inst.hash(), self.plan_q or cell.plan_q, cell.plan_seed, dict(cell.plan_kw))


def scenarios_of(cell) -> list:
    return [("regime-nosurge" if (s == "regime" and not su) else s) for s, su in cell.scenarios]


# ---- per-cell bootstrap ------------------------------------------------------------------------------------------
def _J(rs, g, basis):
    return rs.J(g[f"C_{basis}"], g[f"Lam_{basis}"])


def _div(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(y != 0, x / np.where(y != 0, y, 1.0), np.nan)
    return float(out) if out.ndim == 0 else out


def _ratio(a, b):
    """(est, boot, jack) of a / b, elementwise; NaN where b is 0."""
    return _div(a[0], b[0]), _div(a[1], b[1]), _div(a[2], b[2])


def _diff(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _rel(a, b, ref):
    """(a - b) / ref."""
    return _ratio(_diff(a, b), ref)


def _interval(t, direction=None) -> dict:
    lo, hi = stats.bca(float(t[0]), t[1], t[2])
    out = dict(estimate=float(t[0]), lo=lo, hi=hi)
    if direction:
        out["p"] = stats.p_one_sided(t[1], direction)
    return out


def _resampler(groups: dict, B: int):
    R = {g["seeds"].size for g in groups.values()}
    if len(R) != 1:
        raise ValueError("the groups of a comparison must share their replications")
    return stats.Resampler(R.pop(), B=B)


def _criteria_values(g) -> dict:
    """Per-replication values of the RQ3 criteria (C under the base; the cost criteria per basis below)."""
    return dict(fill=g["fill"], omega2=np.nanmean(g["omega2"].reshape(g["omega2"].shape[0], -1), axis=1),
                eb_omega2=np.nanmean(g["eb_omega2"].reshape(g["eb_omega2"].shape[0], -1), axis=1),
                pool_hours=g["hours_regular"] + g["hours_overtime"], escalations=g["escalated"].sum(axis=1))


def compare_cell(data: Data, layer: str, cell, scen: str, out: dict) -> dict:
    """Every comparison inside one cell and scenario; returns {(policy, basis): J triple} for later use."""
    groups = {p: data.group(layer, cell.key(), p, scen) for p in cell.policies}
    groups = {p: g for p, g in groups.items() if g is not None}
    if not groups:
        return {}
    rs = _resampler(groups, data.B)
    head = dict(layer=layer, label=cell.label, arm=cell.arm, scenario=scen)
    Js = {}
    for basis in BASES:
        for p, g in groups.items():
            t = _J(rs, g, basis)
            Js[(p, basis)] = t
            out["groups"].append(dict(head, policy=p, basis=basis, R=int(g["seeds"].size),
                                      invalid=int((~g["valid"]).sum()), **_interval(t)))
        if "P8" not in groups:
            continue
        ref_name = "P6" if "P6" in groups else None
        for b in groups:
            if b == "P8":
                continue
            ref = Js[(ref_name or b, basis)]
            t = _rel(Js[("P8", basis)], Js[(b, basis)], ref)
            iv = _interval(t)
            out["paired"].append(dict(head, basis=basis, comparison=f"P8-vs-{b}", reference=ref_name or b, **iv,
                                      cls=stats.classify(iv["lo"], iv["hi"])))
        if "P6" in groups:
            g6 = _ratio(_diff(Js[("P6", basis)], Js[("P8", basis)]), Js[("P6", basis)])
            out["paired"].append(dict(head, basis=basis, comparison="G", reference="P6", **_interval(g6), cls=""))
        if "P6" in groups and "P6-n" in groups:
            t = _rel(Js[("P6", basis)], Js[("P6-n", basis)], Js[("P6", basis)])
            iv = _interval(t)
            out["paired"].append(dict(head, basis=basis, comparison="P6-vs-P6-n", reference="P6", **iv,
                                      cls=stats.classify(iv["lo"], iv["hi"])))
    if "P8" in groups:
        vals = {p: _criteria_values(g) for p, g in groups.items()}
        for b in groups:
            if b == "P8" or b not in CORE:
                continue
            for name, better in CRITERIA:
                bases = BASES if name in ("mean_cost", "cvar_cost") else ("-",)
                for basis in bases:
                    if name == "mean_cost":
                        a = rs.mean(groups["P8"][f"C_{basis}"].mean(axis=1))
                        c = rs.mean(groups[b][f"C_{basis}"].mean(axis=1))
                    elif name == "cvar_cost":
                        z8, zb = np.zeros_like(groups["P8"]["C_base"]), np.zeros_like(groups[b]["C_base"])
                        a = rs.J(z8, groups["P8"][f"C_{basis}"])
                        c = rs.J(zb, groups[b][f"C_{basis}"])
                    else:
                        a, c = rs.mean(vals["P8"][name]), rs.mean(vals[b][name])
                    if name in ABSOLUTE:      # a difference of omega already: compared in omega units
                        t = _diff(a, c)
                    else:
                        t = _ratio(_diff(a, c), (abs(c[0]), np.abs(c[1]), np.abs(c[2])))
                    iv = _interval(t)
                    lo, hi = (iv["lo"], iv["hi"]) if better == "lower" else (-iv["hi"], -iv["lo"])
                    # the two values themselves, so that a comparison undefined in relative terms (a benchmark
                    # at 0, e.g. no escalations) still shows what each policy did
                    out["criteria"].append(dict(head, basis=basis, criterion=name, better=better,
                                                comparison=f"P8-vs-{b}", value_P8=float(a[0]), value_b=float(c[0]),
                                                scale="absolute" if name in ABSOLUTE else "relative", **iv,
                                                cls=stats.classify(lo, hi)))
    return Js


# ---- the exposure of H3 and the plan features --------------------------------------------------------------------
def exposure(inst, modes, load: float) -> tuple:
    """(B(x), S(x)): the AI-sourced part of the expected error of the chosen modes at the planned review
    quality delta(load), weighted by V L~, and its share of sum V L~ e^AI (ADR 0022, decision 6, H3)."""
    modes = np.asarray(modes, dtype=int)
    d = float(delta(load, inst.rv))
    t_a, t_b = roc_catch(inst.A, inst.f_a), roc_catch(inst.A, inst.f_b)
    r, _ = reviewer_r_o(inst.eH, d, inst.rv)
    e = inst.eAI.astype(float)
    b = np.zeros((inst.n, len(MODES)))
    b[:, M2A], b[:, M2B] = e * (1 - t_a), e * (1 - t_b)
    b[:, M3] = e * (1 - r)
    b[:, M4] = inst.pi * inst.eA
    w = inst.V.astype(float) * inst.Lt
    B = float(np.sum(w * b[np.arange(inst.n), modes]))
    den = float(np.sum(w * e))
    return B, (B / den if den > 0 else float("nan"))


def autonomy_share(inst, modes) -> float:
    w = inst.V.astype(float) * inst.Lt
    return float(w[np.isin(np.asarray(modes), POOL_FREE)].sum() / w.sum())


def review_load(inst, modes) -> float:
    m3 = np.asarray(modes) == M3
    return float(np.sum(inst.V[m3] * inst.hR[m3]) / inst.H)


# ---- Layer C: the point table ---------------------------------------------------------------------------------
def point_table(data: Data, layer: str, family: str, out: dict) -> list:
    rows = []
    for key, cell in data.cells(layer).items():
        Js = compare_cell(data, layer, cell, "baseline", out)
        pl = data.plans(cell)
        inst = data.instance(cell.spec)
        vals, lev = dict(cell.spec.values), dict(cell.spec.levers)
        rec = dict(layer=layer, arm=cell.arm, label=cell.label, family=family,
                   cv=levers.cv(inst.eAI), mbar=float(np.mean(inst.Lt / inst.L)),
                   rho=float(vals.get("var_D" if family == "gamma" else "rho_D", np.nan)),
                   beta0=float(vals.get("beta0", np.nan)), s_pool=float(vals.get("s_pool", np.nan)),
                   P_scale=float(lev.get("P_scale", 1.0)), k=float(lev.get("k", 1.0)))
        ok = all(p in pl and pl[p].get("modes") is not None and not pl[p].get("failure") for p in ("P6", "P8", "P8-c"))
        ok = ok and all((p, "base") in Js for p in ("P6", "P8"))
        rec["infeasible"] = not ok
        if ok:
            m6, m8, m8c = (np.asarray(pl[p]["modes"]) for p in ("P6", "P8", "P8-c"))
            rec.update(over_capacity=bool(pl["P6"].get("over_capacity") or pl["P8"].get("over_capacity")),
                       autonomy6=autonomy_share(inst, m6), nM3_6=int((m6 == M3).sum()), nM3_8=int((m8 == M3).sum()),
                       load6=review_load(inst, m6), load8=review_load(inst, m8),
                       planned6=float(pl["P6"].get("planned_load", np.nan)),
                       S8=exposure(inst, m8, pl["P8"]["planned_load"])[1],
                       S8c=exposure(inst, m8c, pl["P8-c"]["planned_load"])[1],
                       modes_differ_8_8c=bool((m8 != m8c).any()))
            g6 = data.group(layer, key, "P6", "baseline")
            rec["util6"] = float(np.mean(g6["utilisation"][:, 0])) if g6 is not None else np.nan
            for basis in BASES:
                G = _ratio(_diff(Js[("P6", basis)], Js[("P8", basis)]), Js[("P6", basis)])
                iv = _interval(G)
                rec.update({f"G_{basis}": iv["estimate"], f"G_{basis}_lo": iv["lo"], f"G_{basis}_hi": iv["hi"]})
                for p in ("P6", "P8") + tuple(ABLATIONS):
                    if (p, basis) in Js:
                        rec[f"J_{p}_{basis}"] = float(Js[(p, basis)][0])
            rec["_modes"] = dict(P6=m6.tolist(), P8=m8.tolist())
            rec["_chars"] = dict(V=inst.V.astype(float).tolist(), Lt=inst.Lt.tolist(), m=(inst.Lt / inst.L).tolist(),
                                 eAI=inst.eAI.tolist(), eH=inst.eH.tolist(), A=inst.A.tolist(), phi=inst.phi.tolist(),
                                 h0=inst.h0.tolist())
        rows.append(rec)
    return rows


# ---- hypotheses ---------------------------------------------------------------------------------------------------
def _arr(rows, k):
    return np.array([r[k] for r in rows], dtype=float)


def test_h1(rows, basis, B):
    X = np.column_stack([_arr(rows, "cv"), _arr(rows, "mbar"), _arr(rows, "rho"), _arr(rows, "beta0"),
                         1.0 / _arr(rows, "s_pool")])
    y = _arr(rows, f"G_{basis}")
    est, boot, jack = stats.cluster_boot(len(rows), lambda ix: stats.ols(X[ix], y[ix]), B=B)
    return [dict(part="slope on CV(e^AI)", **stats.summarise_coef(est, boot, jack, 1, "+")),
            dict(part="slope on mean multiplier", **stats.summarise_coef(est, boot, jack, 2, "+"))]


def test_h2(rows, B):
    gc = _arr(rows, "nM3_6") - _arr(rows, "nM3_8")
    gl = _arr(rows, "load6") - _arr(rows, "load8")
    inv = 1.0 / _arr(rows, "s_pool")
    pl = _arr(rows, "planned6")

    def stat(ix):
        return np.array([gc[ix].mean(), gl[ix].mean(), stats.ols(inv[ix], gc[ix])[1], stats.ols(inv[ix], gl[ix])[1],
                         stats.ols(pl[ix], gc[ix])[1]])
    est, boot, jack = stats.cluster_boot(len(rows), stat, B=B)
    names = ("mean gap in M3 tasks (P6 - P8)", "mean gap in review load", "slope of the M3 gap on 1/s_pool",
             "slope of the load gap on 1/s_pool")
    parts = [dict(part=n, **stats.summarise_coef(est, boot, jack, j, "+")) for j, n in enumerate(names)]
    extra = dict(part="slope of the M3 gap on P6's planned load (reported)", **stats.summarise_coef(est, boot, jack,
                                                                                                    4, "+"))
    return parts, extra


def test_h3(rows, B):
    gap = _arr(rows, "S8") - _arr(rows, "S8c")
    rho = _arr(rows, "rho")
    est, boot, jack = stats.cluster_boot(len(rows), lambda ix: np.array([gap[ix].mean(), stats.ols(rho[ix],
                                                                                                    gap[ix])[1]]), B=B)
    return [dict(part="mean S(P8) - S(P8-c)", **stats.summarise_coef(est, boot, jack, 0, "-")),
            dict(part="slope of the gap on rho_D", **stats.summarise_coef(est, boot, jack, 1, "-"))]


def test_h5(rows, basis, B, exogenous=False):
    y = _arr(rows, f"G_{basis}")
    if exogenous:
        comp = (stats.zscore(_arr(rows, "P_scale")) + stats.zscore(_arr(rows, "rho"))) / 2
        coup = stats.zscore(1.0 / _arr(rows, "s_pool"))
    else:
        comp = (stats.zscore(_arr(rows, "mbar")) + stats.zscore(_arr(rows, "rho"))) / 2
        coup = (stats.zscore(_arr(rows, "autonomy6")) + stats.zscore(_arr(rows, "util6"))) / 2
    zc, zu = stats.zscore(comp), stats.zscore(coup)
    X = np.column_stack([zc, zu, zc * zu])
    est, boot, jack = stats.cluster_boot(len(rows), lambda ix: stats.ols(X[ix], y[ix]), B=B)
    return [dict(part="interaction complexity x coupling" + (" (exogenous check)" if exogenous else ""),
                 **stats.summarise_coef(est, boot, jack, 3, "+"))]


def h4_test(data: Data, layer: str, cell, basis: str, out: dict) -> list:
    """H4 on one Layer A cell: the relative increase of every policy under the regime change (with and without
    the surge), with one index matrix for all policies and scenarios."""
    pols = [p for p in cell.policies if p != "oracle"]
    g = {(p, s): data.group(layer, cell.key(), p, s) for p in pols for s in ("baseline", "regime", "regime-nosurge")}
    if any(v is None for v in g.values()):
        return [dict(part="H4 data incomplete", estimate=np.nan, lo=np.nan, hi=np.nan, p=1.0, direction="+")]
    rs = _resampler(g, data.B)
    J = {k: _J(rs, v, basis) for k, v in g.items()}
    inc = {(p, s): _ratio(_diff(J[(p, s)], J[(p, "baseline")]), J[(p, "baseline")]) for p in pols
           for s in ("regime", "regime-nosurge")}
    boots = np.array([inc[(p, "regime")][1] for p in pols])               # (policies, B)
    ranks = (-boots).argsort(axis=0).argsort(axis=0) + 1                   # rank 1 = largest increase
    for i, p in enumerate(pols):
        iv = _interval(inc[(p, "regime")])
        lo_r, hi_r = np.percentile(ranks[i], [2.5, 97.5])
        out["h4"].append(dict(layer=layer, arm=cell.arm, basis=basis, policy=p, **iv,
                              nosurge=float(inc[(p, "regime-nosurge")][0]),
                              rank=int(np.argsort(np.argsort([-inc[(q, "regime")][0] for q in pols]))[i] + 1),
                              rank_lo=int(lo_r), rank_hi=int(hi_r)))
    parts = []
    for x in ("P2", "P5-r"):
        ps = [stats.p_one_sided(_diff(inc[(x, "regime")], inc[(o, "regime")])[1], "+") for o in pols
              if o not in ("P2", "P5-r")]
        parts.append(dict(part=f"{x} increases more than every other policy", estimate=float(inc[(x, "regime")][0]),
                          lo=np.nan, hi=np.nan, p=stats.iut(ps), direction="+"))
        t = _diff(inc[(x, "regime")], inc[(x, "regime-nosurge")])
        parts.append(dict(part=f"{x}: larger with the surge", **_interval(t, "+"), direction="+"))
    return parts


def hypotheses(data: Data, out: dict, B_points: int | None = None) -> None:
    """Every part of H1-H5 per variant, arm and basis; Holm per family; the verdicts (decisions 1, 6, 7)."""
    Bp = B_points or data.B
    decisions = {}
    for variant, (la, lc) in VARIANTS.items():
        family = "gamma" if variant == "gamma" else "probit"
        if not data.rows(lc) and not data.rows(la):
            continue
        pts = point_table(data, lc, family, out) if data.rows(lc) else []
        for r in pts:
            out["points"].append({k: v for k, v in r.items() if not k.startswith("_")})
        out["_points"][variant] = pts
        cells_a = {c.arm: c for c in data.cells(la).values()} if data.rows(la) else {}
        if variant == "main" and cells_a:
            for c in cells_a.values():
                for s in scenarios_of(c):
                    compare_cell(data, la, c, s, out)
        for arm in data.arms:
            rows_all = [r for r in pts if r["arm"] == arm and not r["infeasible"]]
            excluded = sum(1 for r in pts if r["arm"] == arm and r["infeasible"])
            for subset, rows in (("all", rows_all), ("without over-capacity",
                                                      [r for r in rows_all if not r.get("over_capacity")])):
                h23 = {}
                if len(rows) >= 3:
                    h2p, h2x = test_h2(rows, Bp)
                    h23 = dict(H2=h2p + [h2x], H3=test_h3(rows, Bp))
                for basis in BASES:
                    parts = dict(h23)
                    if len(rows) >= 3:
                        parts["H1"] = test_h1(rows, basis, Bp)
                        parts["H5"] = test_h5(rows, basis, Bp) + test_h5(rows, basis, Bp, exogenous=True)
                    if arm in cells_a and subset == "all":
                        parts["H4"] = h4_test(data, la, cells_a[arm], basis, out)
                    pv = {}
                    for h, ps in parts.items():
                        decisive = [p for p in ps if "(reported)" not in p["part"] and "exogenous" not in p["part"]]
                        pv[h] = stats.iut([p["p"] for p in decisive]) if decisive else 1.0
                    hol = stats.holm(pv) if pv else {}
                    for h, ps in parts.items():
                        adj, rej = hol[h]
                        sign = "+" if all((p["estimate"] > 0) == (p["direction"] == "+") for p in ps
                                          if "(reported)" not in p["part"] and "exogenous" not in p["part"]) else "mixed"
                        for p in ps:
                            out["hypotheses"].append(dict(variant=variant, arm=arm, basis=basis, subset=subset,
                                                          hypothesis=h, points=len(rows), excluded=excluded,
                                                          p_hypothesis=pv[h], p_holm=adj, rejected=rej, sign=sign, **p))
                        if subset == "all":
                            decisions[(h, variant, arm, basis)] = (rej, sign)
    out["verdicts"] += verdicts(decisions, data.arms)


def verdicts(decisions: dict, arms) -> list:
    """Supported: rejected after Holm in every arm and both bases of a variant. Robust: every variant run, and
    the decision and the sign the same in every variant, arm and basis (ADR 0022, decisions 6 and 7)."""
    rows = []
    for h in HYPS:
        row = dict(hypothesis=h)
        for variant in VARIANTS:
            ds = [decisions.get((h, variant, a, b)) for a in arms for b in BASES]
            if any(d is None for d in ds):
                row[f"supported_{variant}"] = "not run"
                continue
            row[f"supported_{variant}"] = all(d[0] for d in ds)
            row[f"signs_{variant}"] = ";".join(sorted({d[1] for d in ds}))
        run = [v for v in VARIANTS if row.get(f"supported_{v}") != "not run"]
        cells = [decisions[(h, v, a, b)] for v in run for a in arms for b in BASES]
        row["robust"] = len(run) == len(VARIANTS) and len(set(cells)) == 1
        row["variants_run"] = ",".join(run)
        rows.append(row)
    return rows


# ---- the boundary condition, RQ2 and RQ1 ----------------------------------------------------------------------
def boundary(out: dict) -> None:
    for variant, pts in out["_points"].items():
        for arm in sorted({r["arm"] for r in pts}):      # sorted: ADR 0023, decision 2 (row order, option B)
            rows = [r for r in pts if r["arm"] == arm and not r["infeasible"]]
            if len(rows) < 3:
                continue
            rho = _arr(rows, "rho")
            gap = _arr(rows, "S8") - _arr(rows, "S8c")
            low = rho <= np.quantile(rho, 0.1)
            fit = stats.ols(rho, gap)
            differ = sorted(r["rho"] for r in rows if r["modes_differ_8_8c"])
            for basis in BASES:
                out["boundary"].append(dict(variant=variant, arm=arm, basis=basis, points_lowest_decile=int(low.sum()),
                                            rho_max_lowest_decile=float(rho[low].max()),
                                            G_lowest_decile=float(_arr(rows, f"G_{basis}")[low].mean()),
                                            gap_lowest_decile=float(gap[low].mean()), gap_fitted_at_0=float(fit[0]),
                                            smallest_rho_plans_differ=differ[0] if differ else np.nan))


def rq2(out: dict) -> None:
    for variant, pts in out["_points"].items():
        for arm in sorted({r["arm"] for r in pts}):      # sorted: ADR 0023, decision 2 (row order, option B)
            for basis in BASES:
                rows = [r for r in pts if r["arm"] == arm and not r["infeasible"]]
                elig = [r for r in rows if (r[f"G_{basis}_lo"] > stats.SESOI or r[f"G_{basis}_hi"] < -stats.SESOI)]
                for abl, name in ABLATIONS.items():
                    use = [r for r in elig if f"J_{abl}_{basis}" in r]
                    num = [r[f"J_{abl}_{basis}"] - r[f"J_P8_{basis}"] for r in use]
                    den = [r[f"J_P6_{basis}"] - r[f"J_P8_{basis}"] for r in use]
                    shares = [n / d for n, d in zip(num, den) if d != 0]
                    out["rq2"].append(dict(variant=variant, arm=arm, basis=basis, ablation=abl, externality=name,
                                           points=len(use), excluded=len(rows) - len(use),
                                           pooled_share=float(sum(num) / sum(den)) if use and sum(den) else np.nan,
                                           median_share=float(np.median(shares)) if shares else np.nan))


def rq1(out: dict) -> None:
    pts = out["_points"].get("main", [])
    for arm in sorted({r["arm"] for r in pts}):
        rows = [r for r in pts if r["arm"] == arm and not r["infeasible"]]
        if not rows:
            continue
        for ch in CHARACTERISTICS:
            x = np.concatenate([r["_chars"][ch] for r in rows])
            m8 = np.concatenate([r["_modes"]["P8"] for r in rows])
            m6 = np.concatenate([r["_modes"]["P6"] for r in rows])
            cuts = np.quantile(x, [1 / 3, 2 / 3])
            tert = np.digitize(x, cuts, right=True)
            for t in range(3):
                sel = tert == t
                cnt = Counter(m8[sel].tolist())
                out["rq1"].append(dict(arm=arm, characteristic=ch, tercile=t + 1, n=int(sel.sum()),
                                       share_P8_differs_from_P6=float((m8[sel] != m6[sel]).mean()) if sel.any()
                                       else np.nan, **{f"P8_{MODES[m]}": int(cnt.get(m, 0)) for m in range(len(MODES))}))


# ---- Layer B --------------------------------------------------------------------------------------------------------
def layer_b(data: Data, out: dict) -> None:
    cells = data.cells("B")
    if not data.rows("B"):
        return
    by_arm = defaultdict(dict)
    for c in cells.values():
        by_arm[c.arm][c.truth[1]] = c
        for s in scenarios_of(c):
            compare_cell(data, "B", c, s, out)
    for arm, cs in by_arm.items():
        for dep, c in cs.items():
            for s in scenarios_of(c):
                groups = {p: data.group("B", c.key(), p, s) for p in c.policies}
                if groups.get("oracle") is None:
                    continue
                groups = {p: g for p, g in groups.items() if g is not None}
                rs = _resampler(groups, data.B)
                for basis in BASES:
                    Jo = _J(rs, groups["oracle"], basis)
                    for p, g in groups.items():
                        if p == "oracle":
                            continue
                        iv = _interval(_ratio(_diff(_J(rs, g, basis), Jo), Jo))
                        out["layer_b"].append(dict(arm=arm, design=dep, scenario=s, basis=basis, measure="regret",
                                                   policy=p, **iv))
        if "independent" in cs and "class" in cs:
            ci, cc = cs["independent"], cs["class"]
            for s in ("baseline", "regime"):
                g = {(d, p): data.group("B", c.key(), p, s) for d, c in (("i", ci), ("c", cc)) for p in ("P8", "oracle")}
                if any(v is None for v in g.values()):
                    continue
                rs = _resampler(g, data.B)
                for basis in BASES:
                    reg = {d: _ratio(_diff(_J(rs, g[(d, "P8")], basis), _J(rs, g[(d, "oracle")], basis)),
                                     _J(rs, g[(d, "oracle")], basis)) for d in ("i", "c")}
                    out["layer_b"].append(dict(arm=arm, design="class-minus-independent", scenario=s, basis=basis,
                                               measure="P8 regret difference", policy="P8",
                                               **_interval(_diff(reg["c"], reg["i"]))))


# ---- grids, tornado, sensitivity, added ---------------------------------------------------------------------------
def simple_layer(data: Data, layer: str, out: dict) -> None:
    for c in data.cells(layer).values():
        for s in scenarios_of(c):
            compare_cell(data, layer, c, s, out)


def grids(data: Data, out: dict) -> None:
    if not data.rows("grids"):
        return
    for c in data.cells("grids").values():
        for s in scenarios_of(c):
            Js = compare_cell(data, "grids", c, s, out)
            g, arm, ij = c.label.split(":")
            for basis in BASES:
                if ("P6", basis) in Js and ("P8", basis) in Js and g != "GRID-5":
                    G = _ratio(_diff(Js[("P6", basis)], Js[("P8", basis)]), Js[("P6", basis)])
                    out["grids"].append(dict(grid=g, arm=arm, cell=ij, basis=basis, values=str(dict(c.spec.values)),
                                             levers=str(c.spec.levers), measure="G", **_interval(G)))
                if g == "GRID-5" and ("P8", basis) in Js:
                    for p in ("P2", "P5-r", "P6"):
                        if (p, basis) in Js:
                            t = _ratio(_diff(Js[(p, basis)], Js[("P8", basis)]), Js[("P8", basis)])
                            out["grids"].append(dict(grid=g, arm=arm, cell=ij, basis=basis,
                                                     values=str(dict(c.spec.values)), levers="",
                                                     measure=f"(J({p}) - J(P8)) / J(P8)", **_interval(t)))


def _G_point(data, layer, cell, scen, basis):
    g6, g8 = data.group(layer, cell.key(), "P6", scen), data.group(layer, cell.key(), "P8", scen)
    if g6 is None or g8 is None:
        return np.nan
    j6, j8 = stats.J(g6[f"C_{basis}"], g6[f"Lam_{basis}"]), stats.J(g8[f"C_{basis}"], g8[f"Lam_{basis}"])
    return (j6 - j8) / j6


def tornado(data: Data, out: dict) -> None:
    if not data.rows("oat"):
        return
    base_cells = {}
    for layer in ("A", "robust-v1-A", "robust-gamma-A", "added"):
        for c in data.cells(layer).values():
            if layer == "added" and not c.label.startswith("jev"):
                continue
            tag = "jev" if layer == "added" else {"A": "main", "robust-v1-A": "v1", "robust-gamma-A": "gamma"}[layer]
            base_cells[(tag, c.arm)] = (layer, c)
    for c in data.cells("oat").values():
        tag = "jev" if c.spec.jev else ("v1" if c.spec.reviewer == "global" else ("gamma" if c.spec.family == "gamma"
                                                                                  else "main"))
        row_id, level, arm = c.label.split(":")
        for s in scenarios_of(c):
            for basis in BASES:
                g = _G_point(data, "oat", c, s, basis)
                bl = base_cells.get((tag, arm))
                gb = _G_point(data, bl[0], bl[1], s, basis) if bl else np.nan
                out["tornado"].append(dict(row=row_id, level=level, arm=arm, scenario=s, basis=basis, base=tag,
                                           G=g, G_base=gb, dG=g - gb))


def lift_m4(data: Data, out: dict) -> None:
    for c in data.cells("added").values():
        if not c.label.startswith("lift-m4"):
            continue
        base = next((x for x in data.cells("A").values() if x.arm == c.arm), None)
        if base is None:
            continue
        p_lift, p_base = data.plans(c).get("P8", {}), data.plans(base).get("P8", {})
        if p_lift.get("modes") is None or p_base.get("modes") is None:
            continue
        inst = data.instance(c.spec)
        for i, (a, b) in enumerate(zip(p_base["modes"], p_lift["modes"])):
            if a != b:
                out["lift_m4"].append(dict(arm=c.arm, task=inst.task_ids[i], base_mode=MODES[a], lifted_mode=MODES[b]))
        out["lift_m4"].append(dict(arm=c.arm, task="(tasks changed)",
                                   base_mode=int(sum(a != b for a, b in zip(p_base["modes"], p_lift["modes"]))),
                                   lifted_mode=""))


# ---- plan-level tables ---------------------------------------------------------------------------------------------
def stability(data: Data, out: dict) -> None:
    cells = list(data.cells("stability").values())
    for arm in data.arms:
        base = next((c for c in cells if c.arm == arm and c.plan_q == 1000 and c.plan_seed == 1), None)
        if base is None:
            continue
        pb = data.plans(base)
        for c in cells:
            if c.arm != arm or c is base:
                continue
            pc = data.plans(c)
            for p in c.policies:
                a, b = pb.get(p, {}), pc.get(p, {})
                if a.get("modes") is None or b.get("modes") is None:
                    continue
                ja, jb = a.get("milp_J", {}).get("objective"), b.get("milp_J", {}).get("objective")
                out["stability"].append(dict(arm=arm, variant=c.label.split(":")[1], policy=p,
                                             share_same_mode=float(np.mean(np.asarray(a["modes"]) == np.asarray(b["modes"]))),
                                             milp_J_rel_diff=(jb - ja) / ja if ja and jb is not None else np.nan))


def modemap(data: Data, out: dict) -> None:
    for c in data.cells("modemap").values():
        pl = data.plans(c)
        arm, pool, variant, a = c.label.split(":")
        inst = data.instance(c.spec)
        for p in c.policies:
            m = pl.get(p, {}).get("modes")
            if m is None:
                continue
            for t, mi in zip(inst.task_ids, m):
                out["modemap"].append(dict(arm=arm, s_pool=pool[4:], variant=variant, a=float(a[1:]), policy=p, task=t,
                                           mode=MODES[mi]))


def nu_star(modes_by_nu: list) -> str:
    """The first nu of the grid at which a task is not in M1, given M1 at the smallest nu."""
    if modes_by_nu[0] != M1:
        return "not M1 at the smallest nu"
    for nu, m in zip(NU_GRID, modes_by_nu):
        if m != M1:
            return repr(nu)
    return "M1 throughout"


def pvmap(data: Data, out: dict) -> None:
    table = defaultdict(dict)
    for c in data.cells("pvmap").values():
        arm, fam, nu, a = c.label.split(":")
        pl = data.plans(c)
        inst = data.instance(c.spec)
        for p in c.policies:
            m = pl.get(p, {}).get("modes")
            if m is None:
                continue
            for i in np.flatnonzero(inst.regime.exposed):
                table[(arm, fam, float(a[1:]), p, inst.task_ids[i], inst.archetype[i])][float(nu[2:])] = m[i]
    for (arm, fam, a, p, t, arch), by_nu in sorted(table.items()):
        if len(by_nu) != len(NU_GRID):
            continue
        ms = [by_nu[nu] for nu in NU_GRID]
        out["pvmap"].append(dict(arm=arm, family=fam, a=a, policy=p, task=t, archetype=arch, nu_star=nu_star(ms),
                                 modes=";".join(MODES[m] for m in ms)))


# ---- the whole analysis -------------------------------------------------------------------------------------------
TABLES = ("groups", "paired", "criteria", "notwin", "ranking", "h4", "points", "hypotheses", "verdicts", "boundary",
          "rq2", "rq1", "layer_b", "grids", "tornado", "lift_m4", "stability", "modemap", "pvmap")


def run(root, arms=design.LLM_ARMS, builder=None, B: int = stats.B_REPORT, B_points: int | None = None,
        log=print, plan_q: int | None = None) -> dict:
    data = Data(root, arms, builder, B, plan_q)
    out = {t: [] for t in TABLES}
    out["_points"] = {}
    hypotheses(data, out, B_points)
    log(f"hypotheses: {len(out['hypotheses'])} rows")
    boundary(out)
    rq2(out)
    rq1(out)
    layer_b(data, out)
    for layer in ("sensitivity", "added", "robust-v1-A", "robust-gamma-A"):
        if data.rows(layer):
            simple_layer(data, layer, out)
    grids(data, out)
    tornado(data, out)
    lift_m4(data, out)
    stability(data, out)
    modemap(data, out)
    pvmap(data, out)
    cnt = Counter((r["layer"], r["comparison"], r["cls"]) for r in out["paired"] if r["cls"])
    cnt.update(Counter((r["layer"], f"{r['criterion']}:{r['comparison']}", r["cls"]) for r in out["criteria"]))
    out["notwin"] = [dict(layer=l_, comparison=c_, cls=k_, n=n) for (l_, c_, k_), n in sorted(cnt.items())]
    ranking(out)
    del out["_points"]
    return out


def ranking(out: dict) -> None:
    by = defaultdict(list)
    for r in out["groups"]:
        if r["layer"] in ("A", "B"):
            by[(r["layer"], r["label"], r["scenario"], r["basis"])].append(r)
    rows = []
    for (layer, label, scen, basis), rs in sorted(by.items()):
        for k, r in enumerate(sorted(rs, key=lambda x: x["estimate"]), 1):
            rows.append(dict(layer=layer, label=label, scenario=scen, basis=basis, rank=k, policy=r["policy"]))
    out["ranking"] = rows
