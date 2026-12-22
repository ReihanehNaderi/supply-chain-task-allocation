"""The result figures of the article (Figures 3-8 and supplement Figure S1).

A presentation layer over the Stage 10 drawing helpers of scripts/figures.py. The Stage 10 figures themselves
(results/figures/stage10-*) are the record of ADR 0023 and stay as they were drawn; these functions read the same
verified tables and change only what the reader sees:
- one sign convention: P8's advantage over a benchmark b, (J(b) - J(P8)) / J(P6), so that a positive value favours
  P8 as G does; the interval ends swap and the classes keep their meaning (better is above +1%);
- plain names for the policies, the layers, the cost bases and the variants;
- axis labels in the units of the text (percentage points for the H3 gap), and an AI *error* multiplier.

Functions:
- `advantage_dots`: P8's advantage over each benchmark, per arm, for Layer A (fig-benchmarks) or Layer B
  (fig-misspec);
- `h3`: the H3 gap against rho_D, with decile means and the lowest decile shaded (fig-h3);
- `modemap`: P8's mode shares across the AI error multiplier, measured against lifted (fig-modemap);
- `notwin`: the classes of every paired comparison, by measure and layer (fig-notwin);
- `posthoc`: P8's advantage in the two post hoc runs of ADR 0027, each beside the same comparison in the layer it
  repeats (fig-posthoc).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

import figstyle
import figures as F

POLICY_NAME = {"P1": "P1 all manual", "P2": "P2 maximum rules", "P3": "P3 all agent", "P4": "P4 all approval",
               "P5": "P5 risk tiers", "P5-r": "P5-r rules first", "P6": "P6 task by task",
               "P6-n": "P6-n myopic task by task", "P7": "P7 without CVaR", "P7-d": "P7-d dilution-blind",
               "P7-p": "P7-p propagation-blind", "P8-c": "P8-c correlation-blind", "P-Mahala": "P-Mahala heuristic"}
ORDER = ("P1", "P2", "P3", "P4", "P5", "P5-r", "P-Mahala", "P6", "P6-n", "P7", "P7-d", "P7-p", "P8-c")
SCEN_NAME = {"baseline": "baseline", "regime": "regime change", "demand_shock": "demand shock",
             "ai_drift": "AI drift", "shortage": "reviewer shortage", "regime-nosurge": "regime change, no surge"}
DESIGN_NAME = {"independent": "independent draws", "class": "comonotone draws"}
LAYER_NAME = {"A": "Layer A, nominal", "B": "Layer B, misspecified", "C": "Layer C, design points",
              "robust-v1-A": "fixed-rate reviewer, A", "robust-v1-C": "fixed-rate reviewer, C",
              "robust-gamma-A": "gamma factors, A", "robust-gamma-C": "gamma factors, C", "grids": "phase grids",
              "sensitivity": "sensitivity cases", "added": "added runs"}
LAYER_ORDER = ("A", "B", "C", "robust-v1-A", "robust-v1-C", "robust-gamma-A", "robust-gamma-C", "grids",
               "sensitivity", "added")
FLIP_CLS = {"better": "better", "worse": "worse", "equivalent": "equivalent", "inconclusive": "inconclusive"}


def _advantage(r: dict) -> dict:
    """(J(P8) - J(b)) / J(P6) shown as (J(b) - J(P8)) / J(P6); the class is unchanged (its meaning is P8's)."""
    if not r:
        return r
    neg = lambda k: -F.reporting.num(r.get(k))  # noqa: E731
    return {**r, "estimate": neg("estimate"), "lo": neg("hi"), "hi": neg("lo")}


def _symlog(ax, thresh=2.0):
    """As figures.symlog, with every decade labelled where it fits (the ±10 ticks were unlabelled)."""
    from matplotlib import ticker
    ax.set_xscale("symlog", linthresh=thresh, linscale=1.0)
    ax.xaxis.set_major_locator(ticker.FixedLocator([-100, -10, -1, 0, 1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.margins(x=0.08)


def _class_legend(fig):
    from matplotlib.lines import Line2D
    C = F.CLS
    hs = [Line2D([], [], color=c if c != F.GRID else F.MUTED, marker=m, linestyle="",
                 markerfacecolor=c if c != F.GRID else F.SURFACE) for c, m in (C[k] for k in F.CLS_ORDER)]
    F.legend(fig, hs, ["P8 better (beyond +1 %)", "practically equivalent", "inconclusive", "P8 worse (beyond −1 %)"],
             4)


def advantage_dots(plt, T, layer: str, groups: tuple, basis: str = "base"):
    """Rows of panels, one per (label suffix, scenario) in `groups`; three arms per row."""
    rows = [r for r in T["paired"] if r["layer"] == layer and r["basis"] == basis
            and r["comparison"].startswith("P8-vs-") and r["comparison"] != "P8-vs-oracle"]
    comps = [f"P8-vs-{p}" for p in ORDER if any(r["comparison"] == f"P8-vs-{p}" for r in rows)]
    fig, axes = F.grid_of(plt, len(groups), 3, w=2.8, h=2.5, sharex=True, sharey=True)
    for i, (suffix, scen) in enumerate(groups):
        for j, arm in enumerate(F.ARMS):
            ax = axes[i][j]
            title = DESIGN_NAME.get(suffix, SCEN_NAME.get(scen, scen))
            F.style(ax, f"{F.ARM_NAME[arm]}: {title}",
                    "advantage of P8 (% of J(P6))" if i == len(groups) - 1 else "")
            sub = {r["comparison"]: r for r in rows if r["label"] == f"{arm}:{suffix}" and r["scenario"] == scen}
            if not sub:
                F.empty(ax)
                continue
            F.band(ax, horizontal=False)
            _symlog(ax)
            ys = np.arange(len(comps))
            F.class_dots(ax, [_advantage(sub.get(c, {})) for c in comps], ys)
            ax.set_yticks(ys)
            ax.set_yticklabels([POLICY_NAME[c.replace("P8-vs-", "")] for c in comps], fontsize=figstyle.SIZE_MIN)
    axes[0][0].invert_yaxis()            # once: the y axis is shared, so every call would toggle it again
    _class_legend(fig)
    return fig


POSTHOC_ROWS = (("posthoc-A-lifted", "lifted", "A", "base", "lifted rates"),
                ("posthoc-B-holdeA", "independent+hold:eA", "B", "independent", "$e^A$ held, independent"),
                ("posthoc-B-holdeA", "class+hold:eA", "B", "class", "$e^A$ held, comonotone"))


def posthoc(plt, T, basis: str = "base", scenario: str = "baseline"):
    """The post hoc runs of ADR 0027 (exploratory): one row per run and design, three arms per row. Each benchmark
    shows P8's advantage in the post hoc run (class marker and interval) and, as a vertical tick, the same
    comparison in the layer the run repeats (Layer A for R1, Layer B for R2), at the same scenario and basis."""
    from matplotlib.lines import Line2D
    post = [r for r in T["posthoc-paired"] if r["basis"] == basis and r["scenario"] == scenario]
    ref = [r for r in T["paired"] if r["basis"] == basis and r["scenario"] == scenario]
    comps = [f"P8-vs-{p}" for p in ORDER if any(r["comparison"] == f"P8-vs-{p}" for r in post)]
    fig, axes = F.grid_of(plt, len(POSTHOC_ROWS), 3, w=2.8, h=2.5, sharex=True, sharey=True)
    ys = np.arange(len(comps))
    for i, (layer, suffix, ref_layer, ref_suffix, title) in enumerate(POSTHOC_ROWS):
        for j, arm in enumerate(F.ARMS):
            ax = axes[i][j]
            F.style(ax, f"{F.ARM_NAME[arm]}: {title}",
                    "advantage of P8 (% of J(P6))" if i == len(POSTHOC_ROWS) - 1 else "")
            sub = {r["comparison"]: r for r in post if r["layer"] == layer and r["label"] == f"{arm}:{suffix}"}
            was = {r["comparison"]: r for r in ref if r["layer"] == ref_layer and r["label"] == f"{arm}:{ref_suffix}"}
            if not sub:
                F.empty(ax)
                continue
            F.band(ax, horizontal=False)
            _symlog(ax)
            before = [100 * _advantage(was[c])["estimate"] if c in was else np.nan for c in comps]
            ax.scatter(before, ys, s=46, marker="|", color=F.INK2, linewidths=1.3, zorder=4)
            F.class_dots(ax, [_advantage(sub.get(c, {})) for c in comps], ys)
            ax.set_yticks(ys)
            ax.set_yticklabels([POLICY_NAME[c.replace("P8-vs-", "")] for c in comps], fontsize=figstyle.SIZE_MIN)
    axes[0][0].invert_yaxis()            # once: the y axis is shared
    C = F.CLS
    hs = [Line2D([], [], color=c if c != F.GRID else F.MUTED, marker=m, linestyle="",
                 markerfacecolor=c if c != F.GRID else F.SURFACE) for c, m in (C[k] for k in F.CLS_ORDER)]
    hs.append(Line2D([], [], color=F.INK2, marker="|", linestyle="", markersize=7, markeredgewidth=1.3))
    F.legend(fig, hs, ["P8 better (beyond +1 %)", "practically equivalent", "inconclusive", "P8 worse (beyond −1 %)",
                       "the same comparison in Layer A (top row) or Layer B"], 3)
    return fig


# The one-at-a-time rows that can enter fig-when, with plain names (no internal code in a figure). The rows
# are Stage 6 parameters (OAT-, data/calibrated_params/stage6-sweeps.csv) or simulator assumptions (S, data/raw/
# stage8-assumptions.csv). A row the ranking selects but this map does not name stops the drawing.
WHEN_NAMES = {"OAT-200": "fixed cost of the agent mode", "OAT-198": "fixed cost of the AI-step mode",
              "OAT-201": "wage of a pool hour", "OAT-186": "volumes of the low tier", "S31": "size of the AI drift",
              "OAT-190": "loss per error, third tier", "OAT-195": "error rate of a rule",
              "OAT-189": "loss per error, second tier", "OAT-174": "dependence within one model",
              "OAT-178": "share of rules a change makes wrong", "OAT-187": "volumes of the lowest tier",
              "OAT-126": "AI-step error, carrier selection"}
WHEN_TOP = 8


def when_rows(T, basis: str = "base", top: int = WHEN_TOP) -> list:
    """(row, name, arm, level, dG) of the `top` one-at-a-time rows that move G most (largest |dG| over the arms and
    both levels), main variant, inventory-cost basis; each row at baseline, or in its own scenario where it has
    no baseline (the AI-drift and regime rows)."""
    rows = [r for r in T["tornado"] if r["basis"] == basis and r["base"] == "main"]
    by_row = defaultdict(list)
    for r in rows:
        by_row[r["row"]].append(r)
    picked = {}
    for k, rs in by_row.items():
        scen = "baseline" if any(r["scenario"] == "baseline" for r in rs) else rs[0]["scenario"]
        picked[k] = [r for r in rs if r["scenario"] == scen]
    size = {k: max(abs(F.reporting.num(r["dG"])) for r in rs) for k, rs in picked.items()}
    order = sorted(size, key=lambda k: -size[k])[:top]
    missing = [k for k in order if k not in WHEN_NAMES]
    if missing:
        raise ValueError(f"fig-when: no plain name for {missing}")
    return [(k, WHEN_NAMES[k], r["arm"], r["level"], F.reporting.num(r["dG"])) for k in order for r in picked[k]]


def when(plt, T):
    """fig-when: the change of G (percentage points) when one parameter moves to the low or the high end of its
    range, for the parameters that move G most, per arm (the one-at-a-time sweeps of Layer C's design, simulated)."""
    from matplotlib.lines import Line2D
    data = when_rows(T)
    names = list(dict.fromkeys(n for _, n, *_ in data))
    fig, axes = F.grid_of(plt, 1, 3, w=2.8, h=3.0, sharex=True, sharey=True)
    ys = np.arange(len(names))
    colour = {"low": F.SERIES[0], "high": F.SERIES[1]}
    marker = {"low": "o", "high": "s"}
    for j, arm in enumerate(F.ARMS):
        ax = axes[0][j]
        F.style(ax, F.ARM_NAME[arm], "change of G (percentage points)")
        ax.axvline(0, color=F.AXIS, linewidth=0.8, zorder=1)
        for level in ("low", "high"):
            xs = [100 * dg for _, n, a, lv, dg in data if a == arm and lv == level]
            yy = [names.index(n) for _, n, a, lv, dg in data if a == arm and lv == level]
            ax.scatter(xs, yy, s=26, marker=marker[level], color=colour[level], edgecolors=F.SURFACE, linewidths=0.7,
                       zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels(names, fontsize=figstyle.SIZE_MIN)
    axes[0][0].invert_yaxis()            # once: the y axis is shared
    hs = [Line2D([], [], color=colour[lv], marker=marker[lv], linestyle="") for lv in ("low", "high")]
    F.legend(fig, hs, ["parameter at the low end of its range", "parameter at the high end of its range"], 2)
    return fig


def benchmarks(plt, T):
    return advantage_dots(plt, T, "A", (("base", "baseline"), ("base", "regime")))


def misspec(plt, T):
    return advantage_dots(plt, T, "B", (("independent", "baseline"), ("class", "baseline")))


def h3(plt, T):
    rows = [r for r in T["points"] if r["layer"] == "C" and r.get("infeasible", "False") != "True"]
    fig, axes = F.grid_of(plt, 1, 3, sharey=True)
    rho_all = F.nums(rows, "rho")
    cut = float(np.quantile(rho_all, 0.1)) if rho_all.size else 0.0
    for j, arm in enumerate(F.ARMS):
        ax = axes[0][j]
        sub = [r for r in rows if r["arm"] == arm]
        F.style(ax, F.ARM_NAME[arm], figstyle.symbol("rho_D"),
                "AI exposure share, P8 − P8-c\n(percentage points)" if j == 0 else "")
        if not sub:
            F.empty(ax)
            continue
        rho = F.nums(sub, "rho")
        gap = 100.0 * (F.nums(sub, "S8") - F.nums(sub, "S8c"))
        ax.axvspan(rho.min() - 0.02, cut, color=F.BAND, linewidth=0, zorder=0)
        ax.axhline(0, color=F.AXIS, linewidth=0.8)
        ax.scatter(rho, gap, s=9, color=F.SERIES[0], edgecolors=F.SURFACE, linewidths=0.5, zorder=2)
        edges = np.quantile(rho, np.linspace(0, 1, 11))
        mids, means = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (rho >= a) & (rho <= b)
            if m.any():
                mids.append(float(rho[m].mean()))
                means.append(float(gap[m].mean()))
        ax.plot(mids, means, color=F.INK, linewidth=1.0, marker="o", markersize=2.5, zorder=3)
    return fig


def modemap(plt, T, policy="P8", pool=F.BASE_POOL):
    rows = [r for r in T["modemap"] if r["policy"] == policy and r["s_pool"] == pool]
    variants = ("measured", "lifted")
    fig, axes = F.grid_of(plt, 2, 3, w=2.8, h=1.7, sharex=True, sharey=True)
    for i, var in enumerate(variants):
        for j, arm in enumerate(F.ARMS):
            ax = axes[i][j]
            F.style(ax, f"{F.ARM_NAME[arm]}: {var}", "AI error multiplier $a$" if i == 1 else "",
                    "tasks (%)" if j == 0 else "")
            sub = [r for r in rows if r["arm"] == arm and r["variant"] == var]
            if not sub:
                F.empty(ax)
                continue
            av = F._a_values(sub)
            bottom = np.zeros(len(av))
            for k, mode in enumerate(F.MODES):
                sh = np.array([100.0 * sum(1 for r in sub if F.reporting.num(r["a"]) == a and r["mode"] == mode)
                               / max(1, sum(1 for r in sub if F.reporting.num(r["a"]) == a)) for a in av])
                ax.bar(range(len(av)), sh, bottom=bottom, color=F.SERIES[k], edgecolor=F.SURFACE, linewidth=0.8,
                       width=0.8, hatch=figstyle.MODE_HATCH[mode])
                bottom += sh
            ax.set_xticks(range(len(av)))
            ax.set_xticklabels([f"{a:g}" for a in av], fontsize=figstyle.SIZE_MIN)
            ax.set_ylim(0, 100)
    F.legend(fig, F.mode_handles(), list(F.MODES), 6)
    return fig


def notwin(plt, T):
    counts = defaultdict(lambda: defaultdict(float))
    for r in T["notwin"]:
        meas = r["comparison"].split(":")[0] if ":" in r["comparison"] else "J"
        counts[(meas, r["layer"])][r["cls"]] += np.nan_to_num(F.reporting.num(r["n"]))
    layers = [layer for layer in LAYER_ORDER if any(k[1] == layer for k in counts)]
    measures = [m for m in F.NOTWIN_MEASURES if any(k[0] == m for k in counts)] or ["J"]
    ncol = 4
    nrow = (len(measures) + ncol - 1) // ncol
    fig, axes = F.grid_of(plt, nrow, ncol, w=2.4, h=0.22 * len(layers) + 1.0, sharey=True)
    for k, meas in enumerate(measures):
        ax = axes[k // ncol][k % ncol]
        F.style(ax, "J" if meas == "J" else F.CRIT_NAME.get(meas, meas), "share of comparisons (%)")
        for y, layer in enumerate(layers):
            c = counts.get((meas, layer), {})
            tot = sum(c.values())
            left = 0.0
            for cls in F.CLS_ORDER + ("undefined",):
                w = 100.0 * c.get(cls, 0.0) / tot if tot else 0.0
                if w > 0 and cls == "undefined":
                    ax.barh(y, w, left=left, color=F.SURFACE, edgecolor=F.MUTED, hatch="////", linewidth=0.6,
                            height=0.7)
                elif w > 0:
                    ax.barh(y, w, left=left, color=F.CLS[cls][0], edgecolor=F.SURFACE, linewidth=1.0, height=0.7,
                            hatch=F.CLS_HATCH.get(cls, ""))
                left += w
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([LAYER_NAME[layer] for layer in layers], fontsize=figstyle.SIZE_MIN)
        ax.set_xlim(0, 100)
    axes[0][0].invert_yaxis()            # once: the y axis is shared
    for k in range(len(measures), nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)
    import matplotlib.patches as mp
    F.legend(fig, [mp.Patch(facecolor=F.CLS[c][0], edgecolor=F.SURFACE, hatch=F.CLS_HATCH.get(c, ""))
                   for c in F.CLS_ORDER] + [mp.Patch(facecolor=F.SURFACE, edgecolor=F.MUTED, hatch="////")],
             ["P8 better", "practically equivalent", "inconclusive", "P8 worse", "undefined (benchmark at 0)"], 5)
    return fig
