"""The Stage 10 figures, drawn from the analysis tables only (ADR 0023, decision 4).

Reads <store>/analysis (the 19 frozen tables) and <store>/analysis-extra (the supplementary ones), after checking
each table against its manifest, so a figure can only show a table that was fixed before it was read. Writes
each figure as a 300 dpi PNG and a vector PDF (ADR 0012) and a figure manifest: figure, file, the source
tables and their SHA-256.

Style (the dataviz reference palette, as at Stage 8): one surface and ink; categorical slots in fixed order,
at most three on a scatter and six in a stack; a marker shape with every colour, so the figures stay legible in
greyscale; one panel per arm, never pooled; intervals wherever the table has them; one axis per panel.

The fixed list (ADR 0023): F1a, F1b (H1), F2 (H2), F3 (H3), F4 (H4), F5 (paired differences, one file per
basis), F6 (where P8 does not win), F7 (RQ3 criteria, baseline and regime), F8 (Layer B regret), F9 (the phase
diagrams, one file per grid), F10 (OAT tornado), F11a (mode shares across AI accuracy), F11b (the per-task
phase diagram), F12 (the P-v phase diagram), F13 (externality shares), F14 (modes by task characteristic),
F15 (realised review quality, normal against episode months).

Usage (from the project root):
    python scripts/figures.py results/stage9 --out results/figures
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import reporting  # noqa: E402

import figstyle  # noqa: E402  (scripts/figstyle.py: the journal style and export)

SURFACE, INK, INK2, MUTED, GRID, AXIS = figstyle.SURFACE, "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BAND = "#edece8"           # GRID at 60 % on white, drawn solid: PostScript has no transparency
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]    # reference slots 1-6
MARKERS = ["o", "s", "^", "D", "v", "P"]
CLS = {"better": ("#2a78d6", "o"), "equivalent": (MUTED, "s"), "inconclusive": (GRID, "D"),
       "worse": ("#e34948", "v")}
CLS_ORDER = ("better", "equivalent", "inconclusive", "worse")
# blue "better" and red "worse" print as the same grey: "worse" is cross-hatched in the stacked bars
CLS_HATCH = {"worse": "xxxx"}
DIVERGE = ("#e34948", "#f0efec", "#256abf")      # negative (P8 worse) red, gray midpoint, positive (P8 better) blue
SEQ = ("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")                  # sequential blue ramp
ARMS = ("opus", "gemini", "luna")
ARM_NAME = {"opus": "Opus", "gemini": "Gemini", "luna": "Luna"}
BASES = ("base", "L")
MODES = ("M0", "M1", "M2a", "M2b", "M3", "M4")
FAMILY = {"M0": 0, "M1": 0, "M2a": 1, "M2b": 1, "M3": 2, "M4": 2}
FAMILY_NAME = ("no AI (M0, M1)", "AI inside a workflow (M2a, M2b)", "AI with approval or agent (M3, M4)")
FAMILY_TINT = ("#d4e4f7", "#fbdccd", "#cdeee2")                                # slots 1-3 blended 20 % on the surface
SCEN_A = ("baseline", "demand_shock", "shortage", "ai_drift", "regime", "regime-nosurge")
BASE_POOL = "0.35"                                                             # s_pool of the calibrated base (R42)
SESOI_PCT = 1.0


# ---- drawing helpers ---------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(plt)
    plt.rcParams.update({"axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK})
    return plt


def style(ax, title="", xlabel="", ylabel=""):
    if title:
        ax.set_title(title, fontsize=figstyle.SIZE_TEXT, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=figstyle.SIZE_TEXT)
    ax.set_ylabel(ylabel, fontsize=figstyle.SIZE_TEXT)
    ax.tick_params(labelsize=figstyle.SIZE_SMALL)
    ax.grid(True, color=GRID, linewidth=0.3)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(figstyle.AXIS_LINE)


def band(ax, horizontal=True):
    """The +-1 % region of practical equivalence (ADR 0022, decision 1)."""
    if horizontal:
        ax.axhspan(-SESOI_PCT, SESOI_PCT, color=BAND, linewidth=0, zorder=0)
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    else:
        ax.axvspan(-SESOI_PCT, SESOI_PCT, color=BAND, linewidth=0, zorder=0)
        ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)


def empty(ax, note="no rows in the table"):
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def grid_of(plt, nrows, ncols, w=2.6, h=2.0, sharex=False, sharey=False):
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(3.0, w * ncols), max(2.2, h * nrows)), squeeze=False,
                             sharex=sharex, sharey=sharey, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def legend(fig, handles, labels, ncol=4):
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=ncol, frameon=False, fontsize=figstyle.SIZE_SMALL)


def nums(rows, key):
    return np.array([reporting.num(r.get(key)) for r in rows], dtype=float)


def pct(x):
    return 100.0 * np.asarray(x, dtype=float)


def symlog(ax, thresh=2.0):
    """Linear within +-thresh %, logarithmic beyond: the +-1 % band and gaps of hundreds of % on one axis."""
    from matplotlib import ticker
    ax.set_xscale("symlog", linthresh=thresh, linscale=1.0)
    # labels at every second decade only, so narrow panels do not collide; the others as unlabelled minor ticks;
    # a margin so that a marker at the end of the range is not cut by the frame
    ticks = [-10000, -100, -1, 0, 1, 100, 10000]
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    ax.xaxis.set_minor_locator(ticker.FixedLocator([-1000, -10, 10, 1000]))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.margins(x=0.08)


def dot_ci(ax, ys, est, lo, hi, colours, markers, size=18):
    for y, e, a, b, c, m in zip(ys, est, lo, hi, colours, markers):
        if np.isfinite(a) and np.isfinite(b):
            ax.plot([a, b], [y, y], color=c if c != GRID else MUTED, linewidth=1.0, zorder=2)
        if np.isfinite(e):
            ax.scatter([e], [y], s=size, color=c if c != GRID else SURFACE, marker=m, zorder=3,
                       edgecolors=MUTED if c == GRID else SURFACE, linewidths=0.8)


# ---- the figures -------------------------------------------------------------------------------------------
def f1(plt, T, xkey, xlabel, name):
    rows = [r for r in T["points"] if r["layer"] == "C" and r.get("infeasible", "False") != "True"]
    fig, axes = grid_of(plt, 2, 3, sharex=True)
    for j, arm in enumerate(ARMS):
        for i, basis in enumerate(BASES):
            ax = axes[i][j]
            sub = [r for r in rows if r["arm"] == arm]
            style(ax, f"{ARM_NAME[arm]}, {basis} basis" if i == 0 or True else "", xlabel if i == 1 else "",
                  "G (% of J(P6))" if j == 0 else "")
            if not sub:
                empty(ax)
                continue
            band(ax)
            x, g = nums(sub, xkey), pct(nums(sub, f"G_{basis}"))
            over = np.array([r.get("over_capacity", "False") == "True" for r in sub])
            ax.scatter(x[~over], g[~over], s=10, color=SERIES[0], marker="o", edgecolors=SURFACE, linewidths=0.5,
                       zorder=3)
            ax.scatter(x[over], g[over], s=12, facecolors="none", edgecolors=SERIES[1], marker="s", linewidths=0.8,
                       zorder=3)
    from matplotlib.lines import Line2D
    legend(fig, [Line2D([], [], color=SERIES[0], marker="o", linestyle=""),
                 Line2D([], [], markeredgecolor=SERIES[1], markerfacecolor="none", marker="s", linestyle="")],
           ["Layer C point", "point with an over-capacity plan"], 2)
    fig.suptitle(f"G = (J(P6) − J(P8)) / J(P6) against {xlabel}, Layer C; gray band: ±1 %", fontsize=9, x=0.01,
                 ha="left", color=INK)
    return fig


def f2(plt, T):
    rows = [r for r in T["points"] if r["layer"] == "C" and r.get("infeasible", "False") != "True"]
    fig, axes = grid_of(plt, 2, 3, sharex=True)
    for j, arm in enumerate(ARMS):
        sub = [r for r in rows if r["arm"] == arm]
        for i, (a, b, lab) in enumerate((("nM3_8", "nM3_6", "M3 tasks, P8 − P6"),
                                         ("load8", "load6", "planned load, P8 − P6"))):
            ax = axes[i][j]
            style(ax, ARM_NAME[arm] if i == 0 else "", r"$1/s_\mathrm{pool}$" if i == 1 else "", lab if j == 0 else "")
            if i == 0:
                from matplotlib.ticker import MaxNLocator
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))       # a count of tasks
            if not sub:
                empty(ax)
                continue
            inv = 1.0 / nums(sub, "s_pool")
            ax.axhline(0, color=AXIS, linewidth=0.8)
            ax.scatter(inv, nums(sub, a) - nums(sub, b), s=10, color=SERIES[0], edgecolors=SURFACE, linewidths=0.5)
    fig.suptitle("H2: P8 against P6 on the Layer C plans, against the exogenous load 1/s_pool", fontsize=9, x=0.01,
                 ha="left", color=INK)
    return fig


def f3(plt, T):
    rows = [r for r in T["points"] if r["layer"] == "C" and r.get("infeasible", "False") != "True"]
    fig, axes = grid_of(plt, 1, 3, sharey=True)
    for j, arm in enumerate(ARMS):
        ax = axes[0][j]
        sub = [r for r in rows if r["arm"] == arm]
        style(ax, ARM_NAME[arm], figstyle.symbol("rho_D"), "S(P8) − S(P8-c)" if j == 0 else "")
        if not sub:
            empty(ax)
            continue
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.scatter(nums(sub, "rho"), nums(sub, "S8") - nums(sub, "S8c"), s=10, color=SERIES[0], edgecolors=SURFACE,
                   linewidths=0.5)
    fig.suptitle("H3: AI-sourced exposure share, P8 against the correlation-blind P8-c, against ρ_D", fontsize=9,
                 x=0.01, ha="left", color=INK)
    return fig


def f4(plt, T):
    rows = [r for r in T["h4"] if r["layer"] == "A"]
    pols = list(dict.fromkeys(r["policy"] for r in rows))
    fig, axes = grid_of(plt, 2, 3, h=3.2, sharey=True)
    for i, basis in enumerate(BASES):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}, {basis} basis", "relative increase of J (%)" if i == 1 else "")
            sub = {r["policy"]: r for r in rows if r["arm"] == arm and r["basis"] == basis}
            if not sub:
                empty(ax)
                continue
            ys = np.arange(len(pols))
            rs = [sub.get(p, {}) for p in pols]
            dot_ci(ax, ys, pct(nums(rs, "estimate")), pct(nums(rs, "lo")), pct(nums(rs, "hi")),
                   [SERIES[0]] * len(rs), ["o"] * len(rs))
            ax.scatter(pct(nums(rs, "nosurge")), ys, s=14, facecolors="none", edgecolors=SERIES[1], marker="s",
                       linewidths=0.8, zorder=3)
            ax.set_yticks(ys)
            ax.set_yticklabels(pols)
            ax.axvline(0, color=AXIS, linewidth=0.8)
    from matplotlib.lines import Line2D
    legend(fig, [Line2D([], [], color=SERIES[0], marker="o"),
                 Line2D([], [], markeredgecolor=SERIES[1], markerfacecolor="none", marker="s", linestyle="")],
           ["with the exception surge (95 % BCa)", "without the surge"], 2)
    fig.suptitle("H4: relative increase of J under the regime change, Layer A", fontsize=9, x=0.01, ha="left",
                 color=INK)
    return fig


def class_dots(ax, rows, ys):
    cs = [CLS.get(r.get("cls", ""), (SERIES[0], "o")) for r in rows]
    dot_ci(ax, ys, pct(nums(rows, "estimate")), pct(nums(rows, "lo")), pct(nums(rows, "hi")),
           [c for c, _ in cs], [m for _, m in cs])


def class_legend(fig):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c if c != GRID else MUTED, marker=m, linestyle="",
                 markerfacecolor=c if c != GRID else SURFACE) for c, m in (CLS[k] for k in CLS_ORDER)]
    legend(fig, hs, ["better (below −1 %)", "practically equivalent", "inconclusive", "worse (above +1 %)"], 4)


def f5(plt, T, basis, scenarios=SCEN_A):
    """F5 (ADR 0023). `scenarios` selects rows of panels: the default draws all six (Stage 10); the article's
    condensed figure draws baseline and regime change only, with the full F5 in the supplement (Stage 11;
    a presentation subset logged under ADR 0023)."""
    rows = [r for r in T["paired"] if r["layer"] == "A" and r["basis"] == basis and r["comparison"] != "G"]
    comps = list(dict.fromkeys(r["comparison"] for r in rows))
    fig, axes = grid_of(plt, len(scenarios), 3, w=2.8, h=2.4, sharex=True, sharey=True)
    for i, scen in enumerate(scenarios):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}: {scen}", "(J(P8) − J(b)) / J(P6), %" if i == len(scenarios) - 1 else "")
            sub = {r["comparison"]: r for r in rows if r["arm"] == arm and r["scenario"] == scen}
            if not sub:
                empty(ax)
                continue
            band(ax, horizontal=False)
            symlog(ax)
            ys = np.arange(len(comps))
            class_dots(ax, [sub.get(c, {}) for c in comps], ys)
            ax.set_yticks(ys)
            ax.set_yticklabels([c.replace("-vs-", " vs ") for c in comps], fontsize=figstyle.SIZE_MIN)
    class_legend(fig)
    fig.suptitle(f"Layer A: P8 against each benchmark, {basis} basis (95 % BCa; gray band ±1 %; axis linear "
                 "within ±2 %, logarithmic beyond)", fontsize=9,
                 x=0.01, ha="left", color=INK)
    return fig


NOTWIN_MEASURES = ("J", "mean_cost", "cvar_cost", "fill", "omega2", "eb_omega2", "pool_hours", "escalations")


def f6(plt, T):
    """One panel per measure (J and each RQ3 criterion); one bar per layer; classes summed over the benchmarks.
    The comparison-by-comparison counts are in the results document (block notwin)."""
    counts = defaultdict(lambda: defaultdict(float))
    for r in T["notwin"]:
        meas = r["comparison"].split(":")[0] if ":" in r["comparison"] else "J"
        counts[(meas, r["layer"])][r["cls"]] += np.nan_to_num(reporting.num(r["n"]))
    layers = sorted({layer for _, layer in counts})
    measures = [m for m in NOTWIN_MEASURES if any(k[0] == m for k in counts)] or ["J"]
    ncol = 4
    nrow = (len(measures) + ncol - 1) // ncol
    fig, axes = grid_of(plt, nrow, ncol, w=2.4, h=0.22 * len(layers) + 1.0, sharey=True)
    for k, meas in enumerate(measures):
        ax = axes[k // ncol][k % ncol]
        style(ax, CRIT_NAME.get(meas, meas), "share of cells (%)")
        for y, layer in enumerate(layers):
            c = counts.get((meas, layer), {})
            tot = sum(c.values())
            left = 0.0
            for cls in CLS_ORDER + ("undefined",):
                w = 100.0 * c.get(cls, 0.0) / tot if tot else 0.0
                if w > 0 and cls == "undefined":       # benchmark value 0: a relative difference is undefined
                    ax.barh(y, w, left=left, color=SURFACE, edgecolor=MUTED, hatch="////", linewidth=0.6, height=0.7)
                elif w > 0:
                    ax.barh(y, w, left=left, color=CLS[cls][0], edgecolor=SURFACE, linewidth=1.0, height=0.7,
                            hatch=CLS_HATCH.get(cls, ""))
                left += w
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers, fontsize=figstyle.SIZE_MIN)
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
    for k in range(len(measures), nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)
    import matplotlib.patches as mp
    legend(fig, [mp.Patch(facecolor=CLS[c][0], edgecolor=SURFACE, hatch=CLS_HATCH.get(c, "")) for c in CLS_ORDER]
           + [mp.Patch(facecolor=SURFACE, edgecolor=MUTED, hatch="////")],
           ["P8 better", "practically equivalent", "inconclusive", "P8 worse", "undefined (benchmark value 0)"], 5)
    fig.suptitle("Where P8 does not win: classes of the paired comparisons against the benchmarks, by measure and "
                 "layer", fontsize=9, x=0.01, ha="left", color=INK)
    return fig


CRIT_NAME = {"mean_cost": "mean cost", "cvar_cost": "CVaR of cost", "fill": "fill rate",
             "omega2": r"$\omega_2$", "eb_omega2": r"error-caused $\omega_2$ (ω units)", "pool_hours": "pool hours",
             "escalations": "escalations"}


def f7(plt, T, scen):
    # every RQ3 criterion (ADR 0023, decision 4): the cost criteria on the base basis, the others have no basis ("-").
    # correction: the first version kept basis "base" only and so drew two of the seven criteria.
    rows = [r for r in T["criteria"] if r["layer"] == "A" and r["scenario"] == scen and r["basis"] in ("base", "-")]
    crits = list(dict.fromkeys(r["criterion"] for r in rows))
    comps = list(dict.fromkeys(r["comparison"] for r in rows))
    fig, axes = grid_of(plt, max(1, len(crits)), 3, w=2.8, h=1.5)
    for i, crit in enumerate(crits or [""]):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}: {CRIT_NAME.get(crit, crit)}")
            sub = {r["comparison"]: r for r in rows if r["arm"] == arm and r["criterion"] == crit}
            if not sub:
                empty(ax)
                continue
            band(ax, horizontal=False)
            symlog(ax)
            ys = np.arange(len(comps))
            class_dots(ax, [sub.get(c, {}) for c in comps], ys)
            ax.set_yticks(ys)
            ax.set_yticklabels([c.replace("-vs-", " vs ") for c in comps], fontsize=figstyle.SIZE_MIN)
    class_legend(fig)
    fig.suptitle(f"RQ3 criteria, Layer A, {scen}: P8 against the core benchmarks (relative difference × 100; for "
                 "eb_omega2, the difference in ω units × 100, against the same ±0.01 region)", fontsize=9, x=0.01,
                 ha="left", color=INK)
    return fig


def f8(plt, T):
    rows = [r for r in T["layer_b"] if r["measure"] == "regret" and r["basis"] == "base" and r["scenario"] == "baseline"]
    designs = list(dict.fromkeys(r["design"] for r in rows))
    pols = list(dict.fromkeys(r["policy"] for r in rows))
    fig, axes = grid_of(plt, max(1, len(designs)), 3, h=3.0, sharey=True)
    for i, d in enumerate(designs or [""]):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}: {d} truth", "regret against the oracle (%)" if i == len(designs) - 1 else "")
            sub = {r["policy"]: r for r in rows if r["arm"] == arm and r["design"] == d}
            if not sub:
                empty(ax)
                continue
            ys = np.arange(len(pols))
            rs = [sub.get(p, {}) for p in pols]
            dot_ci(ax, ys, pct(nums(rs, "estimate")), pct(nums(rs, "lo")), pct(nums(rs, "hi")),
                   [SERIES[0]] * len(rs), ["o"] * len(rs))
            ax.set_yticks(ys)
            ax.set_yticklabels(pols, fontsize=figstyle.SIZE_MIN)
            ax.axvline(0, color=AXIS, linewidth=0.8)
            symlog(ax)
    fig.suptitle("Layer B: regret against the oracle at baseline, base basis (95 % BCa)", fontsize=9, x=0.01,
                 ha="left", color=INK)
    return fig


def _diverge_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bgr", DIVERGE)


def _grid_coord(r, kx, ky):
    v = ast.literal_eval(r["values"]) if r["values"] else {}
    if ky is None:                                     # one value key: the second axis is the lever (P_scale)
        lev = ast.literal_eval(r["levers"]) if r["levers"] not in ("", "()") else ()
        return v.get(kx), (lev[0][1] if lev else 0)
    return v.get(kx), v.get(ky)


def f9(plt, T, grid):
    """One row of panels per measure of the grid (G, or the paired measures of GRID-5), one column per arm."""
    rows = [r for r in T["grids"] if r["grid"] == grid and r["basis"] == "base"]
    measures = list(dict.fromkeys(r["measure"] for r in rows)) or [""]
    keys = list(ast.literal_eval(rows[0]["values"])) if rows and rows[0]["values"] else []
    kx = keys[0] if keys else None
    ky = keys[1] if len(keys) > 1 else None
    fig, axes = grid_of(plt, len(measures), 3, w=3.0, h=2.6)
    for i, meas in enumerate(measures):
        # one colour scale per measure, the same for the three arms; every cell also carries its value, so the
        # sign and size read in greyscale print, where both ends of a diverging scale look alike
        mrows = [r for r in rows if r["measure"] == meas and np.isfinite(reporting.num(r["estimate"]))]
        vmax = max([abs(pct(reporting.num(r["estimate"]))) for r in mrows] + [SESOI_PCT])
        im = None
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            sub = [r for r in rows if r["arm"] == arm and r["measure"] == meas]
            title = f"{ARM_NAME[arm]}: {meas}" if len(measures) > 1 else ARM_NAME[arm]
            if not sub or kx is None:
                style(ax, title)
                empty(ax)
                continue
            cs = [_grid_coord(r, kx, ky) for r in sub]
            xs, ys = sorted({c[0] for c in cs}), sorted({c[1] for c in cs})
            Z = np.full((len(ys), len(xs)), np.nan)
            star = np.zeros_like(Z, dtype=bool)
            for r, (x, y) in zip(sub, cs):
                ix, iy = xs.index(x), ys.index(y)
                Z[iy, ix] = pct(reporting.num(r["estimate"]))
                lo, hi = reporting.num(r["lo"]), reporting.num(r["hi"])
                star[iy, ix] = bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))
            im = ax.imshow(Z, origin="lower", cmap=_diverge_cmap(), vmin=-vmax, vmax=vmax, aspect="auto")
            for iy in range(Z.shape[0]):
                for ix in range(Z.shape[1]):
                    if np.isfinite(Z[iy, ix]):
                        v = Z[iy, ix]
                        txt = f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}"
                        txt = ("0.0" if txt in ("-0.0", "-0") else txt).replace("-", "−") + ("*" if star[iy, ix] else "")
                        ax.text(ix, iy, txt, ha="center", va="center", fontsize=figstyle.SIZE_MIN,
                                color=SURFACE if abs(v) > 0.6 * vmax else INK)
            style(ax, title, figstyle.symbol(kx) if i == len(measures) - 1 else "",
                  figstyle.symbol(ky or "P_scale") if j == 0 else "")
            ax.grid(False)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([f"{x:.3g}" for x in xs], fontsize=figstyle.SIZE_MIN, rotation=45)
            ax.set_yticks(range(len(ys)))
            ax.set_yticklabels([f"{y:.3g}" for y in ys], fontsize=figstyle.SIZE_MIN)
        if im is not None:
            cb = fig.colorbar(im, ax=list(axes[i]), shrink=0.9)
            cb.set_label("% (positive: P8 better)", fontsize=figstyle.SIZE_SMALL, color=INK2)
            cb.ax.tick_params(labelsize=figstyle.SIZE_MIN)
    what = "G" if measures == ["G"] else "the paired measures"
    fig.suptitle(f"{grid}: {what} over the grid, base basis; each cell gives its value in %, with * where the 95 % "
                 "interval excludes 0", fontsize=9, x=0.01, ha="left", color=INK)
    return fig


def sweep_names() -> dict:
    p = ROOT / "data" / "calibrated_params" / "stage6-sweeps.csv"
    if not p.is_file():
        return {}
    out = {}
    for r in reporting.read(p):
        scope = f" ({r['scope_1']})" if r.get("scope_1") and r["scope_1"] != "all" else ""
        out[r["sweep_id"]] = f"{r['sweep_id']}: {r['param_1']}{scope}" + (f" × {r['param_2']}" if r.get("param_2") else "")
    return out


def f10(plt, T, top=15):
    names = sweep_names()
    rows = [r for r in T["tornado"] if r["basis"] == "base" and r["scenario"] == "baseline" and r["base"] == "main"]
    # the arms stacked at full width, so the parameter names fit
    fig, axes = grid_of(plt, 3, 1, w=6.5, h=2.5)
    for j, arm in enumerate(ARMS):
        ax = axes[j][0]
        style(ax, ARM_NAME[arm], "dG (percentage points)" if j == len(ARMS) - 1 else "")
        by = defaultdict(dict)
        for r in rows:
            if r["arm"] == arm:
                by[r["row"]][r["level"]] = pct(reporting.num(r["dG"]))
        if not by:
            empty(ax)
            continue
        order = sorted(by, key=lambda k: -max(abs(v) for v in by[k].values() if np.isfinite(v)) if any(
            np.isfinite(v) for v in by[k].values()) else 0)[:top][::-1]
        ax.axvline(0, color=AXIS, linewidth=0.8)
        for y, k in enumerate(order):
            for lev, c, m, off in (("low", SERIES[0], "o", -0.15), ("high", SERIES[1], "s", 0.15)):
                v = by[k].get(lev, np.nan)
                if np.isfinite(v):
                    ax.plot([0, v], [y + off, y + off], color=c, linewidth=2.0)
                    ax.scatter([v], [y + off], s=10, color=c, marker=m, zorder=3)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([names.get(k, k) for k in order], fontsize=figstyle.SIZE_MIN)
    from matplotlib.lines import Line2D
    legend(fig, [Line2D([], [], color=SERIES[0], marker="o"), Line2D([], [], color=SERIES[1], marker="s")],
           ["low level", "high level"], 2)
    fig.suptitle(f"OAT: change in G from the base, the {top} largest per arm (baseline, base basis)", fontsize=9,
                 x=0.01, ha="left", color=INK)
    return fig


def _a_values(rows):
    return sorted({reporting.num(r["a"]) for r in rows})


def mode_handles() -> list:
    """Legend patches of the six modes, with the hatches that tell them apart in greyscale print."""
    import matplotlib.patches as mp
    return [mp.Patch(facecolor=SERIES[k], edgecolor=SURFACE, hatch=figstyle.MODE_HATCH[m]) for k, m in enumerate(MODES)]


def f11a(plt, T, policy):
    rows = [r for r in T["modemap"] if r["policy"] == policy]
    combos = [(p, v) for p in sorted({r["s_pool"] for r in rows}, key=float) for v in ("measured", "lifted")]
    fig, axes = grid_of(plt, max(1, len(combos)), 3, w=2.8, h=1.6, sharex=True, sharey=True)
    for i, (pool, var) in enumerate(combos or [("", "")]):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}: " + r"$s_\mathrm{pool}$" + f" = {pool}, {var}",
                  "AI accuracy multiplier $a$" if i == len(combos) - 1 else "", "tasks (%)" if j == 0 else "")
            sub = [r for r in rows if r["arm"] == arm and r["s_pool"] == pool and r["variant"] == var]
            if not sub:
                empty(ax)
                continue
            av = _a_values(sub)
            bottom = np.zeros(len(av))
            for k, mode in enumerate(MODES):
                sh = np.array([100.0 * sum(1 for r in sub if reporting.num(r["a"]) == a and r["mode"] == mode)
                               / max(1, sum(1 for r in sub if reporting.num(r["a"]) == a)) for a in av])
                ax.bar(range(len(av)), sh, bottom=bottom, color=SERIES[k], edgecolor=SURFACE, linewidth=0.8, width=0.8,
                       hatch=figstyle.MODE_HATCH[mode])
                bottom += sh
            ax.set_xticks(range(len(av)))
            ax.set_xticklabels([f"{a:g}" for a in av], fontsize=figstyle.SIZE_MIN)
            ax.set_ylim(0, 100)
    legend(fig, mode_handles(), list(MODES), 6)
    fig.suptitle(f"Mode shares of {policy}'s plans across AI accuracy, the multiplier a applied to the AI error rates "
                 "(measured: the measured rates, zero rates staying zero; lifted: zero rates starting at their Stage 6 "
                 "high value, ADR 0022 decision 5)", fontsize=9, x=0.01, ha="left", color=INK)
    return fig


def f11b(plt, T, policy="P8", variant="measured", pool=BASE_POOL):
    rows = [r for r in T["modemap"] if r["policy"] == policy and r["variant"] == variant and r["s_pool"] == pool]
    tasks = sorted({r["task"] for r in rows})
    av = _a_values(rows)
    fig, axes = grid_of(plt, 1, 3, w=3.4, h=max(3.0, 0.17 * len(tasks) + 1.0))
    for j, arm in enumerate(ARMS):
        ax = axes[0][j]
        style(ax, ARM_NAME[arm], "AI accuracy multiplier $a$")
        ax.grid(False)
        sub = {(r["task"], reporting.num(r["a"])): r["mode"] for r in rows if r["arm"] == arm}
        if not sub:
            empty(ax)
            continue
        for y, t in enumerate(tasks):
            prev = None
            for x, a in enumerate(av):
                m = sub.get((t, a), "")
                ax.add_patch(_rect(x, y, FAMILY_TINT[FAMILY[m]] if m in FAMILY else SURFACE))
                ax.text(x, y, m, ha="center", va="center", fontsize=figstyle.SIZE_MIN, color=INK)
                if prev is not None and m != prev:
                    ax.plot([x - 0.5, x - 0.5], [y - 0.5, y + 0.5], color=INK, linewidth=1.0)
                prev = m
        ax.set_xlim(-0.5, len(av) - 0.5)
        ax.set_ylim(len(tasks) - 0.5, -0.5)
        ax.set_xticks(range(len(av)))
        ax.set_xticklabels([f"{a:g}" for a in av], fontsize=figstyle.SIZE_MIN)
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels(tasks if j == 0 else [], fontsize=figstyle.SIZE_MIN)
    import matplotlib.patches as mp
    legend(fig, [mp.Patch(facecolor=c, edgecolor=AXIS) for c in FAMILY_TINT], list(FAMILY_NAME), 3)
    fig.suptitle(f"Phase diagram: {policy}'s mode for each task across AI accuracy (s_pool {pool}, {variant}); a "
                 "line marks a change of mode", fontsize=9, x=0.01, ha="left", color=INK)
    return fig


def _rect(x, y, colour):
    import matplotlib.patches as mp
    return mp.Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, facecolor=colour, edgecolor=SURFACE, linewidth=0.8)


def f12(plt, T, policy="P8"):
    rows = [r for r in T["pvmap"] if r["policy"] == policy]
    fams = list(dict.fromkeys(r["family"] for r in rows))
    from experiments import design
    nus = list(design.NU_GRID)
    fig, axes = grid_of(plt, max(1, len(fams)), 3, w=2.8, h=2.4)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    im = None
    for i, fam in enumerate(fams or [""]):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}: {fam} rules", r"rule volatility $\nu$ (per month)" if i == len(fams) - 1 else "",
                  "AI accuracy multiplier $a$" if j == 0 else "")
            ax.grid(False)
            sub = [r for r in rows if r["arm"] == arm and r["family"] == fam]
            if not sub:
                empty(ax)
                continue
            av = _a_values(sub)
            Z = np.full((len(av), len(nus)), np.nan)
            for ia, a in enumerate(av):
                ms = [r["modes"].split(";") for r in sub if reporting.num(r["a"]) == a]
                for k in range(len(nus)):
                    col = [m[k] for m in ms if len(m) > k]
                    Z[ia, k] = 100.0 * sum(1 for m in col if m == "M1") / max(1, len(col))
            im = ax.imshow(Z, origin="lower", cmap=cmap, vmin=0, vmax=100, aspect="auto")
            ax.set_xticks(range(len(nus)))
            ax.set_xticklabels([f"{n:g}" for n in nus], fontsize=figstyle.SIZE_MIN, rotation=45)
            ax.set_yticks(range(len(av)))
            ax.set_yticklabels([f"{a:g}" for a in av], fontsize=figstyle.SIZE_MIN)
    if im is not None:
        cb = fig.colorbar(im, ax=[a for row in axes for a in row], shrink=0.7)
        cb.set_label("tasks exposed to the rules that stay in M1 (%)", fontsize=figstyle.SIZE_SMALL, color=INK2)
        cb.ax.tick_params(labelsize=figstyle.SIZE_MIN)
    fig.suptitle(f"P-v phase diagram: share of exposed tasks that {policy} keeps in the deterministic workflow M1",
                 fontsize=9, x=0.01, ha="left", color=INK)
    return fig


def f13(plt, T):
    rows = [r for r in T["rq2"] if r["variant"] == "main"]
    exts = list(dict.fromkeys(r["externality"] for r in rows))
    fig, axes = grid_of(plt, 2, 3, w=2.6, h=1.8, sharex=True, sharey=True)
    for i, basis in enumerate(BASES):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}, {basis} basis", "share of G (%)" if i == 1 else "")
            sub = {r["externality"]: r for r in rows if r["arm"] == arm and r["basis"] == basis}
            if not sub:
                empty(ax)
                continue
            ys = np.arange(len(exts))
            v = pct([reporting.num(sub.get(e, {}).get("pooled_share")) for e in exts])
            med = pct([reporting.num(sub.get(e, {}).get("median_share")) for e in exts])
            ax.barh(ys, np.nan_to_num(v), color=SERIES[0], height=0.6)
            ax.scatter(med, ys, s=14, color=INK, marker="D", zorder=3)
            ax.set_yticks(ys)
            ax.set_yticklabels(exts, fontsize=figstyle.SIZE_SMALL)
            ax.axvline(0, color=AXIS, linewidth=0.8)
    from matplotlib.lines import Line2D
    import matplotlib.patches as mp
    legend(fig, [mp.Patch(color=SERIES[0]), Line2D([], [], color=INK, marker="D", linestyle="")],
           ["pooled share", "median share over points"], 2)
    fig.suptitle("RQ2: the share of G explained by each externality (ablations), main variant", fontsize=9, x=0.01,
                 ha="left", color=INK)
    return fig


CHAR_NAME = {"V": r"volume $V$", "Lt": r"effective loss $\tilde{L}$", "m": r"multiplier $m=\tilde{L}/L$",
             "eAI": r"AI error $e^\mathrm{AI}$", "eH": r"human error $e^\mathrm{H}$", "A": r"escalation quality $A$",
             "phi": r"rule coverage $\varphi$", "h0": r"manual hours $h_0$"}


def f14(plt, T):
    # one row per characteristic and one column per arm, so each panel is legible at print size
    rows = T["rq1"]
    chars = list(dict.fromkeys(r["characteristic"] for r in rows))
    fig, axes = grid_of(plt, max(1, len(chars)), 3, w=2.2, h=1.05, sharex=True, sharey=True)
    for i, ch in enumerate(chars or [""]):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, ARM_NAME[arm] if i == 0 else "", "tercile" if i == len(chars) - 1 else "",
                  "tasks (%)" if j == 0 else "")
            if j == 2:
                ax.text(1.03, 0.5, CHAR_NAME.get(ch, ch), transform=ax.transAxes, rotation=270, ha="left",
                        va="center", fontsize=figstyle.SIZE_SMALL)
            sub = sorted([r for r in rows if r["arm"] == arm and r["characteristic"] == ch], key=lambda r: r["tercile"])
            if not sub:
                empty(ax)
                continue
            bottom = np.zeros(len(sub))
            total = np.maximum(1.0, nums(sub, "n"))              # the P8_M* columns are counts out of n
            for k, mode in enumerate(MODES):
                v = 100.0 * np.nan_to_num(nums(sub, f"P8_{mode}")) / total
                ax.bar(range(len(sub)), v, bottom=bottom, color=SERIES[k], edgecolor=SURFACE, linewidth=0.8, width=0.8,
                       hatch=figstyle.MODE_HATCH[mode])
                bottom += v
            ax.set_xticks(range(len(sub)))
            ax.set_xticklabels([r["tercile"] for r in sub], fontsize=figstyle.SIZE_MIN)
            ax.set_ylim(0, 100)
    legend(fig, mode_handles(), list(MODES), 6)
    fig.suptitle("RQ1: P8's modes by tercile of each task characteristic", fontsize=9, x=0.01, ha="left", color=INK)
    return fig


def f15(plt, T):
    rows = [r for r in T.get("extra_rq", []) if r["measure"] == "catch" and r["layer"] == "A"]
    # a policy with no M3 case has no catch rate (n = 0): drawn only where it has one, and named in a note
    scens = ("regime", "regime-nosurge")
    has = {r["policy"] for r in rows if r["scenario"] in scens and np.isfinite(reporting.num(r.get("estimate")))}
    allp = list(dict.fromkeys(r["policy"] for r in rows))
    pols = [p for p in allp if p in has] or allp
    none = [p for p in allp if p not in has]
    fig, axes = grid_of(plt, 2, 3, h=3.0, sharey=True)
    for i, scen in enumerate(scens):
        for j, arm in enumerate(ARMS):
            ax = axes[i][j]
            style(ax, f"{ARM_NAME[arm]}: {scen}", "realised catch probability" if i == 1 else "")
            sub = [r for r in rows if r["arm"] == arm and r["scenario"] == scen]
            if not sub:
                empty(ax)
                continue
            ys = np.arange(len(pols))
            for k, (period, off) in enumerate((("normal", -0.15), ("episode", 0.15))):
                d = {r["policy"]: r for r in sub if r["period"] == period}
                rs = [d.get(p, {}) for p in pols]
                dot_ci(ax, ys + off, nums(rs, "estimate"), nums(rs, "lo"), nums(rs, "hi"),
                       [SERIES[k]] * len(rs), [MARKERS[k]] * len(rs))
            ax.set_yticks(ys)
            ax.set_yticklabels(pols, fontsize=figstyle.SIZE_MIN)
    from matplotlib.lines import Line2D
    legend(fig, [Line2D([], [], color=SERIES[0], marker="o"), Line2D([], [], color=SERIES[1], marker="s")],
           ["normal months", "episode months"], 2)
    note = f" Policies with no M3 case, hence no catch rate: {', '.join(none)}." if none else ""
    fig.suptitle("Realised review quality in the regime change, with and without the exception surge "
                 f"(pre-specified, computed outside the frozen code).{note}", fontsize=9, x=0.01, ha="left",
                 color=INK)
    return fig


# ---- the fixed list ---------------------------------------------------------------------------------------------
def figure_list(T) -> list:
    """(name, function, source tables)."""
    grids = sorted({r["grid"] for r in T.get("grids", [])})
    out = [("F1a", lambda p: f1(p, T, "cv", r"CV($e^\mathrm{AI}$)", "F1a"), ["points"]),
           ("F1b", lambda p: f1(p, T, "mbar", r"$\bar{m}$ (mean multiplier)", "F1b"), ["points"]),
           ("F2", lambda p: f2(p, T), ["points"]),
           ("F3", lambda p: f3(p, T), ["points"]),
           ("F4", lambda p: f4(p, T), ["h4"]),
           ("F5-base", lambda p: f5(p, T, "base"), ["paired"]),
           ("F5-L", lambda p: f5(p, T, "L"), ["paired"]),
           ("F6", lambda p: f6(p, T), ["notwin"]),
           ("F7-baseline", lambda p: f7(p, T, "baseline"), ["criteria"]),
           ("F7-regime", lambda p: f7(p, T, "regime"), ["criteria"]),
           ("F8", lambda p: f8(p, T), ["layer_b"])]
    out += [(f"F9-{g}", (lambda g: lambda p: f9(p, T, g))(g), ["grids"]) for g in grids]
    out += [("F10", lambda p: f10(p, T), ["tornado"]),
            ("F11a-P8", lambda p: f11a(p, T, "P8"), ["modemap"]),
            ("F11a-P6", lambda p: f11a(p, T, "P6"), ["modemap"]),
            ("F11b", lambda p: f11b(p, T), ["modemap"]),
            ("F12", lambda p: f12(p, T), ["pvmap"]),
            ("F13", lambda p: f13(p, T), ["rq2"]),
            ("F14", lambda p: f14(p, T), ["rq1"]),
            ("F15", lambda p: f15(p, T), ["extra_rq"])]
    return out


def load_tables(store: Path) -> tuple:
    """The verified tables (rows) and {name: sha256} of every table that went in."""
    T, hashes = {}, {}
    for folder in (store / "analysis", store / "analysis-extra"):
        if not (folder / reporting.MANIFEST).is_file():
            continue
        man = reporting.manifest(folder)
        for name, path in reporting.verified(folder).items():
            T[name] = reporting.read(path)
            hashes[name] = man[name]["sha256"]
    return T, hashes


def run(store, out, prefix="stage10", log=print, tiff_dir=None) -> list:
    """Every figure of the fixed list, at print size, in every format (scripts/figstyle.py), with one manifest row
    per figure: its files, size, source tables and their SHA-256, and the caption draft (the former title)."""
    store, out = Path(store), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    T, hashes = load_tables(store)
    plt = _plt()
    rows = []
    for name, fn, sources in figure_list(T):
        fig = fn(plt)
        caption = figstyle.caption_from_title(fig)
        w, h = figstyle.size(fig, "full")
        figstyle.letters(fig)
        paths = figstyle.export(fig, out / f"{prefix}-{name}", tiff_dir)
        rows.append(dict(figure=name, files=";".join(p.name for p in paths if p.parent == out),
                         tiff=";".join(p.name for p in paths if p.suffix == ".tif"),
                         width_mm=f"{w:.1f}", height_mm=f"{h:.1f}", sources=";".join(sources),
                         source_sha256=";".join(hashes.get(s, "") for s in sources), caption=caption))
        plt.close(fig)
        log(f"{name}: written")
    reporting.write_csv(out / f"{prefix}-manifest.csv", rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store")
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--prefix", default="stage10")
    ap.add_argument("--tiff", default=None,
                    help="also write 600 dpi LZW TIFF files (submission) into this folder (git-ignored)")
    args = ap.parse_args()
    rows = run(args.store, args.out, args.prefix, tiff_dir=Path(args.tiff) if args.tiff else None)
    print(f"wrote {len(rows)} figures ({', '.join(figstyle.FORMATS)}"
          f"{', tif' if args.tiff else ''}) and the figure manifest to {args.out}")


if __name__ == "__main__":
    main()
