"""Figure 2 of the article, the study design.

The flow from the calibration to the statistics, with the components of the simulation that evaluates every
plan (Sections 4 and 5; the simulator specification in online supplement S4, the experimental design in online supplement S4). Every count in the figure is read from
`results/article-numbers.yml` (the generated numbers of the article), so that the figure and the text cannot disagree.
"""

from __future__ import annotations

from pathlib import Path

import yaml

import figstyle
import figures
from fig_model import ARROW, FRAME, GRIDLINE, INK, INK2, NODE, T_SMALL, _arrow, _box, _panel, _t

ROOT = Path(__file__).resolve().parents[2]
NUMBERS = ROOT / "results" / "article-numbers.yml"
W, H = 165.0, 104.0
KEYS = ("plan_q", "eval_q", "R_A", "R_C", "lhs_points", "n_tasks", "ci_level", "rope_pct", "holm_level",
        "sim_warmup", "sim_measured", "arm_opus", "arm_gemini", "arm_luna", "jev_name")


def numbers(path: Path = NUMBERS) -> dict:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in KEYS if k not in d]
    if missing:
        raise KeyError(f"results/article-numbers.yml lacks {missing}")
    return {k: str(d[k]["value"]) for k in KEYS}


def _lines(ax, x, y, rows, size=T_SMALL, step=3.1, color=INK):
    for k, s in enumerate(rows):
        _t(ax, x, y - step * k, s, size=size, color=color)


def draw(plt, n: dict | None = None):
    n = n or numbers()
    fig = plt.figure(figsize=(W * figstyle.MM, H * figstyle.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # (a) calibration
    _panel(ax, 2, 55, 50, 47, "a", "Calibration")
    _lines(ax, 5, 91.5, ("LLM measurements, no expert elicitation:",), color=INK)
    _lines(ax, 7, 87.8, (f"three arms, one per vendor: {n['arm_opus']},", f"{n['arm_gemini']}, {n['arm_luna']};",
                         f"the decision engine {n['jev_name']}",
                         r"tasks with known answers: $e^{AI}$, $A$, $e^A$, $\pi$, $\kappa$,",
                         "staleness, dependence of errors"), size=5.5, step=2.8, color=INK2)
    _lines(ax, 5, 72.6, ("literature ranges, by rules fixed in advance:",))
    _lines(ax, 7, 68.9, ("people, the reviewer, economics", "assumptions: marked, every one swept"), size=5.5,
           step=2.8, color=INK2)
    _box(ax, 5, 57.2, 44, 5.2, face="#f6f5f1", rounded=True, lw=0.4)
    _t(ax, 27, 59.8, f"{n['n_tasks']} tasks; every value with a range", size=T_SMALL, ha="center")

    # (b) planning
    _panel(ax, 58, 55, 44, 47, "b", "Planning")
    _lines(ax, 61, 91.5, ("fourteen policies:",))
    _lines(ax, 63, 87.8, ("portfolio optimum P8 and its ablations", "task by task P6, P6-n",
                          "rules P1-P4, practitioner tiers P5, P5-r", "literature heuristic P-Mahala"), size=5.5,
           step=2.8, color=INK2)
    _lines(ax, 61, 74.4, (f"planned once per arm on {n['plan_q']}", "scenarios (HiGHS), then kept fixed"))
    _box(ax, 61, 57.2, 38, 9.6, face="#f6f5f1", rounded=True, lw=0.4)
    _lines(ax, 63, 64.0, ("model-evaluated J on an", f"independent set of {n['eval_q']}"), size=5.5, step=2.8)

    # (c) the simulation
    _panel(ax, 108, 55, 55, 47, "c", "Evaluation by simulation")
    xs = (111.0, 123.5, 136.0, 148.5)
    for k, (x, code, name) in enumerate(zip(xs, ("E4", "E3", "E2", "E1"),
                                             ("supplier", "manuf.-importer", "distributor", "retailer"))):
        _box(ax, x, 86.2, 11.0, 6.2, face="#ffffff" if code == "E4" else NODE, ls=(0, (2, 1.2)) if code == "E4" else "-")
        _t(ax, x + 5.5, 89.3, code, size=T_SMALL, ha="center", fontweight="bold")
        _t(ax, x + 5.5, 85.2, name, size=4.6, ha="center", va="top", color=INK2)
        if k:
            _arrow(ax, (xs[k - 1] + 11.0, 90.2), (x, 90.2), lw=0.5, ms=4.5)
            _arrow(ax, (x, 88.2), (xs[k - 1] + 11.0, 88.2), lw=0.5, ms=4.5, color=INK2)
    _t(ax, 160.0, 94.0, r"goods $\rightarrow$, orders $\leftarrow$", size=4.8, ha="right", color=INK2)
    _lines(ax, 111, 80.4, ("AR(1) demand; weekly order-up-to on a shared forecast",
                           "cases of every task, handled in its planned mode",
                           "one FIFO pool with overtime; quality from the realised load",
                           "monthly AI-error factors; errors become nine events",
                           "and propagate; shipments wait for their tasks"), size=5.3, step=2.75, color=INK2)
    _box(ax, 111, 57.2, 49, 7.6, face="#f6f5f1", rounded=True, lw=0.4)
    _t(ax, 135.5, 62.6, r"paired error-free run: loss $\Lambda_n = C_n - C^0_n$", size=5.5, ha="center")
    _t(ax, 135.5, 59.2, r"$J=\bar C+\lambda\,\mathrm{CVaR}_\alpha(\Lambda)$, " f"{n['sim_warmup']} + {n['sim_measured']} months",
       size=5.5, ha="center")

    # (d) the experiments
    _panel(ax, 2, 2, 100, 48, "d", "Experiments (paired replications, common random numbers)")
    cols = ((5, "Layer A: nominal", ("every policy, three arms,", "six scenarios (baseline, demand",
                                     "shock, AI drift, reviewer shortage,", "regime change with and without",
                                     "its surge)", f"R = {n['R_A']} replications")),
            (38, "Layer B: misspecified", ("true parameters drawn from their", "ranges, mostly above the plan's",
                                           "values, independently or by class;", "the oracle is P8 planned on",
                                           "the truth; regret against it", f"R = {n['R_A']} replications")),
            (71, "Layer C: hypotheses", (f"a Latin hypercube of {n['lhs_points']} points:",
                                         r"pool $s_{pool}$, propagation $P_{scale}$,", r"dependence $\rho_D$, "
                                         r"deference $\beta_0$,", r"dispersion $u$; H1-H3, H5",
                                         "(H4 in Layer A)", f"R = {n['R_C']} per point")))
    for x, title, rows in cols:
        _t(ax, x, 40.4, title, size=T_SMALL, fontweight="bold")
        _lines(ax, x, 36.8, rows, size=5.3, step=2.75, color=INK2)
    ax.plot([5, 99], [17.6, 17.6], color=GRIDLINE, linewidth=0.5)
    _lines(ax, 5, 14.4, ("also: robustness (a fixed-rate reviewer, a gamma factor family), sensitivity cases,",
                         "one-at-a-time sweeps, phase grids, mode maps across AI accuracy, added runs;",
                         "post hoc, after the results and reported apart: two runs on the rates measured at zero"),
           size=5.3, step=2.9, color=INK2)

    # (e) the statistics
    _panel(ax, 108, 2, 55, 48, "e", "Statistics, fixed in advance")
    _lines(ax, 111, 39.8, ("per arm and cost basis, never pooled",
                           r"paired differences relative to $J(\mathrm{P6})$;",
                           r"$G=(J(\mathrm{P6})-J(\mathrm{P8}))/J(\mathrm{P6})$",
                           f"{n['ci_level']}% BCa intervals over whole replications",
                           f"practical equivalence within ±{n['rope_pct']}%",
                           "one-sided bootstrap p; intersection-union",
                           f"Holm at {n['holm_level']} per arm, basis and variant",
                           "supported: rejected in every arm and basis",
                           "robust: the same under both variants"), size=5.5, step=3.6)

    # the flow
    _arrow(ax, (52.3, 78.0), (57.7, 78.0))
    _arrow(ax, (102.3, 78.0), (107.7, 78.0))
    _t(ax, 105.0, 79.2, "plans", size=5.0, ha="center", va="bottom", color=INK2)
    _arrow(ax, (135.5, 54.7), (135.5, 50.3))
    _arrow(ax, (102.3, 26.0), (107.7, 26.0))
    return fig
