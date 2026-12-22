"""Synthetic analysis tables for the Stage 10 reporting tests (figures.py, results_tables.py).

The headers are those the frozen analysis and scripts/supplementary.py write; the values are small and
synthetic (a fixed seed). The tests never read a calibrated table, and the dress rehearsal's tables are
git-ignored, so the tests build their own.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import reporting  # noqa: E402

ARMS = ("opus", "gemini", "luna")
BASES = ("base", "L")
MODES = ("M0", "M1", "M2a", "M2b", "M3", "M4")
POLICIES = ("P1", "P2", "P3", "P4", "P5", "P5-r", "P6", "P6-n", "P7", "P7-d", "P7-p", "P8", "P8-c", "P-Mahala")
SCEN_A = ("baseline", "demand_shock", "shortage", "ai_drift", "regime", "regime-nosurge")
A_GRID = (0.0, 0.5, 1.0, 2.0)
CLASSES = ("better", "equivalent", "inconclusive", "worse")


def interval(rng, scale=0.05):
    e = float(rng.normal(0, scale))
    h = float(abs(rng.normal(0, scale / 3)))
    return dict(estimate=e, lo=e - h, hi=e + h)


def tables(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    T = {k: [] for k in ("groups", "paired", "criteria", "notwin", "ranking", "h4", "points", "hypotheses",
                         "verdicts", "boundary", "rq2", "rq1", "layer_b", "grids", "tornado", "lift_m4",
                         "stability", "modemap", "pvmap", "extra_milp", "extra_rq", "extra_ops", "extra_h2")}
    for arm in ARMS:
        for basis in BASES:
            for scen in SCEN_A:
                for pol in POLICIES:
                    T["groups"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen, policy=pol,
                                            basis=basis, R=300, invalid=0, estimate=1e6 * (1 + rng.random()),
                                            lo=0, hi=0))
                for pol in POLICIES:
                    if pol == "P8":
                        continue
                    iv = interval(rng)
                    T["paired"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen, basis=basis,
                                            comparison=f"P8-vs-{pol}", reference="P6", cls=rng.choice(CLASSES), **iv))
                for crit in ("mean_cost", "cvar_cost", "fill"):
                    for comp in ("P8-vs-P6", "P8-vs-P7"):
                        T["criteria"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen,
                                                  basis=basis, criterion=crit, better="lower", comparison=comp,
                                                  value_P8=1.0, value_b=1.0, scale="relative",
                                                  cls=rng.choice(CLASSES), **interval(rng)))
                ranked = list(rng.permutation(POLICIES))
                T["ranking"] += [dict(layer="A", label=f"{arm}:base", scenario=scen, basis=basis, rank=i + 1,
                                      policy=p) for i, p in enumerate(ranked)]
            for i, pol in enumerate(POLICIES):
                T["h4"].append(dict(layer="A", arm=arm, basis=basis, policy=pol, nosurge=float(rng.random() / 10),
                                    rank=i + 1, rank_lo=max(1, i), rank_hi=i + 2, **interval(rng)))
            for pt in range(12):
                T["paired"].append(dict(layer="C", label=f"{arm}:point{pt:03d}", arm=arm, scenario="baseline",
                                        basis=basis, comparison="G", reference="P6", cls="", **interval(rng, 0.2)))
            for h, parts in (("H1", ("slope on CV(e^AI)", "slope on mean multiplier")), ("H2", ("mean gap",)),
                             ("H3", ("mean S(P8) - S(P8-c)",)), ("H4", ("P2 increases more",)), ("H5", ("interaction",))):
                for subset in ("all", "without over-capacity"):
                    for part in parts:
                        T["hypotheses"].append(dict(variant="main", arm=arm, basis=basis, subset=subset,
                                                    hypothesis=h, points=128, excluded=0, p_hypothesis=0.01,
                                                    p_holm=0.02, rejected=arm != "luna", sign="+", part=part,
                                                    p=0.01, direction="+", **interval(rng)))
            T["boundary"].append(dict(variant="main", arm=arm, basis=basis, points_lowest_decile=13,
                                      rho_max_lowest_decile=0.08, G_lowest_decile=0.01, gap_lowest_decile=-0.001,
                                      gap_fitted_at_0=-0.0005, smallest_rho_plans_differ=0.1))
            for ab, ext in (("P7-d", "dilution"), ("P7-p", "propagation"), ("P8-c", "correlation")):
                T["rq2"].append(dict(variant="main", arm=arm, basis=basis, ablation=ab, externality=ext, points=100,
                                     excluded=28, pooled_share=float(rng.random()), median_share=float(rng.random())))
            for design in ("independent", "class"):
                for pol in POLICIES:
                    T["layer_b"].append(dict(arm=arm, design=design, scenario="baseline", basis=basis,
                                             measure="regret", policy=pol, **interval(rng)))
            T["layer_b"].append(dict(arm=arm, design="class-minus-independent", scenario="baseline", basis=basis,
                                     measure="P8 regret difference", policy="P8", **interval(rng)))
            for k in range(4):
                for lev in ("low", "high"):
                    T["tornado"].append(dict(row=f"OAT-{k + 1:03d}", level=lev, arm=arm, scenario="baseline",
                                             basis=basis, base="main", G=0.02, G_base=0.01, dG=float(rng.normal(0, .01))))
            for grid, vals in (("GRID-1", ("beta0", "s")), ("GRID-4", ("beta0",)), ("GRID-5", ("chi", "tau_AI"))):
                measures = ("(J(P6) - J(P8)) / J(P8)", "(J(P2) - J(P8)) / J(P8)") if grid == "GRID-5" else ("G",)
                for meas in measures:
                    for x in (0.0, 0.5):
                        for y in (0.0, 1.0):
                            v = {vals[0]: x} if len(vals) == 1 else {vals[0]: x, vals[1]: y}
                            lev = f"(('P_scale', {1 + y}),)" if len(vals) == 1 else "()"
                            T["grids"].append(dict(grid=grid, arm=arm, cell=f"{int(x)}{int(y)}", basis=basis,
                                                   values=str(v), levers=lev, measure=meas, **interval(rng)))
        for k in range(10):
            row = dict(layer="C", arm=arm, label=f"{arm}:point{k:03d}", family="probit", cv=float(rng.random() / 2),
                       mbar=float(1 + rng.random()), rho=float(rng.random()), beta0=0.5, s_pool=float(0.25 + rng.random() / 2),
                       P_scale=1.0, k=1.0, infeasible=False, over_capacity=bool(k == 0), autonomy6=0.5,
                       nM3_6=int(rng.integers(0, 6)), nM3_8=int(rng.integers(0, 6)), load6=float(rng.random()),
                       load8=float(rng.random()), planned6=0.5, S8=float(rng.random() / 10), S8c=float(rng.random() / 10),
                       modes_differ_8_8c=False, util6=0.8)
            for b in BASES:
                iv = interval(rng, 0.2)
                row.update({f"G_{b}": iv["estimate"], f"G_{b}_lo": iv["lo"], f"G_{b}_hi": iv["hi"]})
            T["points"].append(row)
        for ch in ("V", "m", "eAI"):
            for terc in (1, 2, 3):
                counts = rng.multinomial(120, np.ones(len(MODES)) / len(MODES))      # counts out of n, as the analysis
                T["rq1"].append(dict(arm=arm, characteristic=ch, tercile=terc, n=120, share_P8_differs_from_P6=0.2,
                                     **{f"P8_{m}": int(k) for m, k in zip(MODES, counts)}))
        T["lift_m4"].append(dict(arm=arm, task="E3-06", base_mode="M3", lifted_mode="M4"))
        for variant in ("q2000", "seed2"):
            for pol in ("P6", "P8"):
                T["stability"].append(dict(arm=arm, variant=variant, policy=pol, share_same_mode=0.97,
                                           milp_J_rel_diff=0.001))
        for pool in ("0.35", "0.9"):
            for variant in ("measured", "lifted"):
                for a in A_GRID:
                    for pol in ("P6", "P8"):
                        for t in range(6):
                            T["modemap"].append(dict(arm=arm, s_pool=pool, variant=variant, a=a, policy=pol,
                                                     task=f"E1-{t + 1:02d}", mode=MODES[(t + int(a)) % len(MODES)]))
        for fam in ("classification", "company"):
            for a in A_GRID:
                for pol in ("P6", "P8"):
                    for t in range(3):
                        ms = ";".join(rng.choice(("M1", "M2a", "M3"), size=6))
                        T["pvmap"].append(dict(arm=arm, family=fam, a=a, policy=pol, task=f"E2-{t + 1:02d}",
                                               archetype="A1", nu_star="0.004", modes=ms))
        for scen in ("baseline", "regime", "regime-nosurge"):
            for pol in POLICIES:
                for basis in BASES:
                    T["extra_milp"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen, policy=pol,
                                                basis=basis, plan_hash="abc", J_sim=1e6, J_milp=9e5, J_milp_expected=1,
                                                J_milp_cvar=1, J_milp_fixed=1, rel_gap=-0.1))
                for period in ("normal", "episode"):
                    T["extra_rq"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen, policy=pol,
                                              period=period, measure="catch", n=300, **interval(rng, 0.5)))
                T["extra_ops"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen, policy=pol,
                                           measure="truncation_share", echelon="all", n=300, **interval(rng)))
        for k in range(10):
            for meas in ("delta_P6", "delta_P8", "delta_P8_minus_P6"):
                T["extra_h2"].append(dict(layer="C", label=f"{arm}:point{k:03d}", arm=arm, measure=meas, n=20,
                                          **interval(rng, 0.02)))
    T["verdicts"] = [dict(hypothesis=h, supported_main=True, signs_main="+", supported_v1=False, signs_v1="mixed",
                          supported_gamma=True, signs_gamma="+", robust=False, variants_run="main,v1,gamma")
                     for h in ("H1", "H2", "H3", "H4", "H5")]
    T["notwin"] = [dict(layer=layer, comparison=comp, cls=c, n=int(rng.integers(1, 9))) for layer in ("A", "C")
                   for comp in ("P8-vs-P6", "mean_cost:P8-vs-P6") for c in CLASSES]
    return T


EXTRA = ("extra_milp", "extra_rq", "extra_ops", "extra_h2")
EXTRA_OAT = ("extra_oat_paired", "extra_oat_criteria")


def step5_tables(T: dict, rng) -> None:
    """The tables that the blocks read beyond the original fixtures (ADR 0023): the OAT tables of
    supplementary.py --oat, added-run groups, Layer B and robustness paired rows, the criteria in every scenario,
    the other review-quality measures, and one constructed worse cell."""
    T["extra_oat_paired"], T["extra_oat_criteria"] = [], []
    for arm in ARMS:
        for k in range(3):
            for lev in ("low", "high"):
                label = f"OAT-{k + 1:03d}:{lev}:{arm}"
                for basis in BASES:
                    iv = interval(rng, 0.004)
                    T["extra_oat_paired"].append(dict(layer="oat", label=label, arm=arm, scenario="baseline",
                                                      basis=basis, comparison="P8-vs-P6", reference="P6",
                                                      cls=CLASSES[k % 4], **iv))
                    T["extra_oat_paired"].append(dict(layer="oat", label=label, arm=arm, scenario="baseline",
                                                      basis=basis, comparison="G", reference="P6", cls="",
                                                      estimate=-iv["estimate"], lo=-iv["hi"], hi=-iv["lo"]))
                    T["extra_oat_criteria"].append(dict(layer="oat", label=label, arm=arm, scenario="baseline",
                                                        basis=basis, criterion="mean_cost", better="lower",
                                                        comparison="P8-vs-P6", value_P8=1.0, value_b=1.0,
                                                        scale="relative", cls=CLASSES[(k + 1) % 4], **interval(rng)))
        for run in ("single-firm", "lift-m4"):
            for scen in ("baseline", "regime"):
                for basis in BASES:
                    for pol in ("P3", "P4", "P5", "P6", "P7", "P8"):
                        T["groups"].append(dict(layer="added", label=f"{run}:{arm}", arm=arm, scenario=scen,
                                                policy=pol, basis=basis, R=300, invalid=0,
                                                estimate=1e6 * (1 + rng.random()), lo=0, hi=0))
        for layer, label in (("B", f"{arm}:independent"), ("robust-v1-A", f"{arm}:base")):
            for basis in BASES:
                for b in ("P3", "P4", "P5", "P6", "P7"):
                    T["paired"].append(dict(layer=layer, label=label, arm=arm, scenario="baseline", basis=basis,
                                            comparison=f"P8-vs-{b}", reference="P6", cls=rng.choice(CLASSES),
                                            **interval(rng)))
        for scen in ("regime", "regime-nosurge"):
            for pol in ("P6", "P8"):
                for period in ("normal", "episode"):
                    for meas in ("delta", "override"):
                        T["extra_rq"].append(dict(layer="A", label=f"{arm}:base", arm=arm, scenario=scen, policy=pol,
                                                  period=period, measure=meas, n=300, **interval(rng, 0.5)))
    T["criteria"].append(dict(layer="A", label="opus:base", arm="opus", scenario="baseline", basis="-",
                              criterion="escalations", better="lower", comparison="P8-vs-P3", value_P8=2.0,
                              value_b=0.0, scale="relative", cls="undefined", estimate=float("nan"),
                              lo=float("nan"), hi=float("nan")))
    T["paired"].append(dict(layer="A", label="gemini:base", arm="gemini", scenario="shortage", basis="L",
                            comparison="P8-vs-P4", reference="P6", cls="worse", estimate=0.05, lo=0.03, hi=0.07))


def write_store(root: Path, seed: int = 7) -> dict:
    """Write the tables under <root>/analysis, <root>/analysis-extra and <root>/analysis-extra-oat, each with its
    manifest."""
    T = tables(seed)
    step5_tables(T, np.random.default_rng(seed + 1))
    for name, rows in T.items():
        folder = root / ("analysis-extra" if name in EXTRA else "analysis-extra-oat" if name in EXTRA_OAT
                         else "analysis")
        reporting.write_csv(folder / f"{name}.csv", rows)
    for folder in ("analysis", "analysis-extra", "analysis-extra-oat"):
        reporting.write_manifest(root / folder)
    return T
