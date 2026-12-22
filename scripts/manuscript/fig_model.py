"""Figure 1 of the article, the model.

Every element follows Section 3 of the article:
- (a) the task portfolio: tasks at the firm's three echelons (E3 manufacturer-importer, E2 distributor, E1
  retailer), propagation P_ij downstream, the effective loss and the downstream multiplier d_i (§3.4);
- (b) the execution modes: who does the work, and how each mode is exposed to the common AI-error factor
  (§3.2, §3.6), in the mode colours and hatches of the result figures (scripts/figures.py);
- (c) the shared review pool: the plan's load, deference, review quality and the catch and override of approval
  (§3.3, the piecewise form with its cap);
- (d) correlated AI errors: the shared difficulty D and the factors S_A and S_B of the two models (§3.5);
- (e) the regime change: a common cause with mode-specific lags (§3.9);
- (f) the portfolio optimum: objective, constraints and the CVaR of the loss (§3.7).

The evaluation by simulation moved to Fig. 2 (scripts/manuscript/fig_design.py). The charts in (c), (e) and (f)
are schematic: they carry no data and no numbers.
"""

from __future__ import annotations

import numpy as np

import figstyle
import figures

INK, INK2 = figures.INK, figures.INK2
FRAME, GRIDLINE, ARROW = "#b9b8b0", "#d9d8d2", "#52514e"
NODE = "#efeee9"
W, H = 165.0, 124.0
T_TITLE, T_BODY, T_SMALL = 7.5, 6.5, 6.0
HATCH = {"M0": "", "M1": "////", "M2": "....", "M3": "\\\\\\\\", "M4": ""}
# (code, family, work done by, AI exposure to the common factor) -- the model of article Section 3 and online supplement S1
MODE_ROWS = (("M0", 0, "a person", "none"),
             ("M1", 0, r"rules; a person on the rest", "none"),
             ("M2", 1, r"AI; a person on escalations", r"$1-t_{i\theta}$"),
             ("M3", 2, r"AI; a reviewer on every case", r"$1-r_i-o_i$"),
             ("M4", 2, r"agent; a person on returns", r"$\pi_i$"))
MODE_NAMES = {"M0": "manual", "M1": "deterministic workflow", "M2": r"AI step in a workflow ($\theta$ = a, b)",
              "M3": "AI with human approval", "M4": "autonomous agent"}


def _panel(ax, x, y, w, h, letter, title):
    import matplotlib.patches as mp
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", facecolor="#ffffff",
                                   edgecolor=FRAME, linewidth=0.6))
    ax.text(x + 2.2, y + h - 2.2, f"({letter})", ha="left", va="top", fontsize=T_TITLE, fontweight="bold", color=INK)
    ax.text(x + 7.2, y + h - 2.2, title, ha="left", va="top", fontsize=T_TITLE, fontweight="bold", color=INK)


def _arrow(ax, a, b, rad=0.0, lw=0.75, color=ARROW, style="-|>", ms=6.5, shrink=0.0, ls="-"):
    import matplotlib.patches as mp
    ax.add_patch(mp.FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, linewidth=lw, color=color,
                                    connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink,
                                    joinstyle="miter", capstyle="butt", linestyle=ls))


def _t(ax, x, y, s, size=T_BODY, ha="left", va="center", color=INK, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, **kw)


def _node(ax, x, y, r, label="", face=NODE, size=T_SMALL):
    import matplotlib.patches as mp
    ax.add_patch(mp.Circle((x, y), r, facecolor=face, edgecolor=ARROW, linewidth=0.6))
    if label:
        _t(ax, x, y, label, size=size, ha="center")


def _box(ax, x, y, w, h, face="#ffffff", edge=ARROW, lw=0.5, hatch="", rounded=True, ls="-"):
    import matplotlib.patches as mp
    style = "round,pad=0,rounding_size=0.8" if rounded else "square,pad=0"
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=face, edgecolor=edge, linewidth=lw,
                                   hatch=hatch, linestyle=ls))


# ---- the panels ---------------------------------------------------------------------------------------------------
def panel_tasks(ax):
    x0, y0, w, h = 2, 64, 52, 58
    _panel(ax, x0, y0, w, h, "a", "Task portfolio")
    cols = ((12, "E3", "manufacturer-\nimporter"), (28, "E2", "distributor"), (44, "E1", "retailer"))
    for x, code, name in cols:
        _t(ax, x, 112.6, code, size=T_BODY, ha="center", fontweight="bold")
        _t(ax, x, 109.6, name, size=5.5, ha="center", va="top", color=INK2, linespacing=1.0)
    nodes = {"a": (12, 98), "b": (12, 86.5), "c": (28, 100.5), "d": (28, 89), "e": (44, 99), "f": (44, 87.5)}
    r = 2.4
    for k, (x, y) in nodes.items():
        _node(ax, x, y, r, "i" if k == "a" else "j" if k == "d" else "")
    for a, b, rad in (("a", "c", -0.15), ("a", "d", 0.12), ("b", "d", -0.1), ("c", "e", -0.12), ("d", "e", 0.15),
                      ("d", "f", -0.1)):
        (xa, ya), (xb, yb) = nodes[a], nodes[b]
        v = np.array([xb - xa, yb - ya]) / np.hypot(xb - xa, yb - ya)
        _arrow(ax, (xa + r * v[0], ya + r * v[1]), (xb - r * v[0], yb - r * v[1]), rad=rad, lw=0.6, ms=5.5)
    _t(ax, 20, 93.2, r"$P_{ij}$", size=T_SMALL, ha="center", color=INK2)
    ax.plot([5.5, 50.5], [82.5, 82.5], color=GRIDLINE, linewidth=0.5)
    lines = (r"each task $i$: volume $V_i$, direct loss $L_i$, hours $h^0_i$,",
             r"error rates $e^H_i$, $e^{AI}_i$, $e^A_i$, AUROC $A_i$,",
             r"rule coverage $\varphi_i$, feasible modes $F_i$",
             r"effective loss $\tilde L=(I-P)^{-1}L$;",
             r"downstream multiplier $d_i=\tilde L_i/L_i\geq 1$")
    for k, s in enumerate(lines):
        _t(ax, 5, 79.4 - 3.0 * k, s, size=T_SMALL)


def panel_modes(ax):
    x0, y0, w, h = 58, 64, 54, 58
    _panel(ax, x0, y0, w, h, "b", r"Execution modes, $x_{im}$")
    _t(ax, 70.0, 113.2, "work done by", size=5.5, color=INK2)
    _t(ax, 110.0, 113.2, "exposure to the AI factor", size=5.5, color=INK2, ha="right")
    ax.plot([60.5, 110.0], [111.4, 111.4], color=GRIDLINE, linewidth=0.5)
    for k, (code, fam, who, expo) in enumerate(MODE_ROWS):
        yc = 106.4 - 8.0 * k
        _box(ax, 60.5, yc - 2.6, 7.4, 5.2, face=figures.FAMILY_TINT[fam], hatch=HATCH[code], rounded=False)
        _t(ax, 64.2, yc, code, size=T_SMALL, ha="center", fontweight="bold",
           bbox=dict(boxstyle="square,pad=0.08", facecolor="#ffffff", edgecolor="none"))
        _t(ax, 70.0, yc + 1.5, MODE_NAMES[code], size=T_SMALL)
        _t(ax, 70.0, yc - 1.5, who, size=5.5, color=INK2)
        _t(ax, 110.0, yc - 1.5, expo, size=5.5, color=INK2, ha="right")
    ax.plot([60.5, 110.0], [70.2, 70.2], color=GRIDLINE, linewidth=0.5)
    _t(ax, 85.25, 67.2, r"one mode per task: $\sum_m x_{im}=1$, $x_{im}=0$ for $m\notin F_i$", size=T_SMALL,
       ha="center", color=INK2)


def panel_pool(ax):
    x0, y0, w, h = 116, 94, 47, 28
    _panel(ax, x0, y0, w, h, "c", "Shared review pool")
    chain = (r"plan $x$", r"load $\rho(x)$", r"deference $\beta(\rho)$", r"quality $\delta=1-\beta$")
    for k, s in enumerate(chain):
        _t(ax, 119.0, 114.0 - 3.6 * k, s, size=T_SMALL)
        if k:
            _arrow(ax, (120.2, 114.0 - 3.6 * k + 2.6), (120.2, 114.0 - 3.6 * k + 1.0), lw=0.5, ms=4.0)
    _t(ax, 119.0, 99.2, r"M3: catch $r_i$, override $o_i$", size=5.5, color=INK2)
    _t(ax, 119.0, 96.4, r"both $\propto\delta(\rho)$", size=5.5, color=INK2)
    # review quality: flat to rho0, falling with slope sigma, floored at 1 - beta_max (schematic)
    ox, oy, ow, oh = 143.5, 99.0, 17, 14
    ax.plot([ox, ox, ox + ow], [oy + oh, oy, oy], color=ARROW, linewidth=0.5)
    xs = np.array([0, 0.45, 0.82, 1.0])
    ys = np.array([0.80, 0.80, 0.30, 0.30])
    ax.plot(ox + xs * ow, oy + ys * oh, color=INK, linewidth=0.9)
    ax.plot([ox + 0.45 * ow] * 2, [oy, oy + 0.80 * oh], color=GRIDLINE, linewidth=0.5, linestyle=(0, (2, 1.5)))
    _t(ax, ox + 0.45 * ow, oy - 0.6, r"$\rho_0$", size=T_SMALL, ha="center", va="top")
    _t(ax, ox + ow, oy - 0.6, r"$\rho$", size=T_SMALL, ha="right", va="top")
    _t(ax, ox - 0.5, oy + 0.80 * oh, r"$1-\beta_0$", size=5.0, ha="right", color=INK2)
    _t(ax, ox - 0.5, oy + 0.30 * oh, r"$1-\beta_{max}$", size=5.0, ha="right", color=INK2)
    _t(ax, ox + 0.66 * ow, oy + 0.62 * oh, r"$\sigma$", size=5.5, color=INK2)
    _t(ax, ox + 0.2, oy + oh + 0.6, r"$\delta(\rho)$", size=T_SMALL, va="bottom")


def panel_correlation(ax):
    x0, y0, w, h = 116, 64, 47, 27
    _panel(ax, x0, y0, w, h, "d", "Correlated AI errors")
    r = 2.4
    sa, d, sb = (125.0, 83.0), (125.0, 76.0), (125.0, 69.0)
    _node(ax, *sa, r, r"$S_A$")
    _node(ax, *d, r, r"$D$")
    _node(ax, *sb, r, r"$S_B$")
    boxes = {"A": (134.0, 78.6, "AI step (M2, M3)", r"$D\cdot S_A$"), "B": (134.0, 66.6, "agent (M4)", r"$D\cdot S_B$")}
    for key, (bx, by, title, z) in boxes.items():
        _box(ax, bx, by, 26.5, 6.6, face=figures.FAMILY_TINT[1 if key == "A" else 2], rounded=True)
        _t(ax, bx + 1.4, by + 4.6, title, size=T_SMALL)
        _t(ax, bx + 1.4, by + 1.9, "error factor " + z, size=5.5, color=INK2)
    for (x, y), (bx, by) in ((sa, (134.0, 82.0)), (d, (134.0, 80.6)), (d, (134.0, 71.6)), (sb, (134.0, 70.2))):
        v = np.array([bx - x, by - y]) / np.hypot(bx - x, by - y)
        _arrow(ax, (x + r * v[0], y + r * v[1]), (bx, by), lw=0.6, ms=5.0)
    for (x, y), lab in ((sa, r"$\rho_S$"), (d, r"$\rho_D$"), (sb, r"$\rho_S$")):
        _t(ax, x - r - 0.6, y, lab, size=5.5, ha="right", color=INK2)
    _t(ax, 139.5, 65.3, "human errors carry no factor", size=5.0, ha="center", color=INK2)


def panel_regime(ax):
    import matplotlib.patches as mp
    x0, y0, w, h = 2, 2, 52, 58
    _panel(ax, x0, y0, w, h, "e", "Regime change")
    for k, s in enumerate((r"a share $\chi$ of one family of rules", r"becomes wrong; monthly probability $p$,",
                           r"rule volatility $\nu=p\chi$")):
        _t(ax, 5, 50.6 - 3.3 * k, s, size=T_SMALL)
    # the timeline: the change at t0, then each source of error until its own lag
    tx0, tx1, ty = 16.0, 50.0, 34.5
    lanes = ((r"rules (M1)", 0.45, r"wrong until $\tau_1$"), (r"AI step", 0.45, r"stale until $\tau_{AI}$"),
             (r"people", 0.22, r"adapt after $\tau_0$"))
    ax.plot([tx0, tx0], [ty - 17.5, ty + 2.0], color=INK, linewidth=0.8)
    _t(ax, tx0, ty + 2.6, "change", size=5.5, ha="center", va="bottom")
    for k, (name, frac, lab) in enumerate(lanes):
        y = ty - 5.0 * k
        _t(ax, 4.5, y, name, size=5.5, color=INK2)
        ax.add_patch(mp.Rectangle((tx0, y - 1.4), (tx1 - tx0) * frac, 2.8, facecolor="#f6d4c4", edgecolor=ARROW,
                                  linewidth=0.5, hatch="////"))
        _t(ax, tx0 + (tx1 - tx0) * frac + 1.2, y, lab, size=5.5, color=INK2)
    ax.plot([tx0, tx1], [ty - 14.5, ty - 14.5], color=ARROW, linewidth=0.5)
    _t(ax, tx1, ty - 15.3, "months", size=5.0, ha="right", va="top", color=INK2)
    for k, s in enumerate((r"stale AI output looks correct;",
                           r"exceptions $\times(1+\gamma)$ load the pool;",
                           r"losses of exposed tasks $\times(1+\eta)$")):
        _t(ax, 5, 13.6 - 3.3 * k, s, size=T_SMALL)


def panel_objective(ax):
    x0, y0, w, h = 58, 2, 105, 58
    _panel(ax, x0, y0, w, h, "f", "Portfolio optimum (P8), a mixed-integer programme")
    _t(ax, 61, 48.0, r"$\min_x\ \sum_i\sum_m x_{im}K_{im}\;+\;\mathbb{E}[\Lambda(x)]\;+\;\lambda\,\mathrm{CVaR}_\alpha"
                     r"(\Lambda(x))$", size=8.0)
    rows = (r"subject to: one mode per task; feasibility $m\in F_i$; pool capacity $\rho(x)\leq\rho_{max}$",
            r"review quality exact: SOS2 on the breakpoints of $\delta(\rho)$",
            r"CVaR linearised on $Q$ scenarios with $\zeta$ and $\eta_k$",
            r"error loss $\Lambda(x)=\sum_i\sum_m x_{im}V_i\tilde L_i\varepsilon_{im}$",
            r"$K_{im}$: fixed cost $\Phi_{im}$, operating cost and wages",
            r"$\varepsilon_{im}$: realised error share, with the factors of (d)",
            r"regime episodes: one state per month, with its load and errors",
            r"$\lambda$: weight on the tail; $\alpha$: tail level")
    for k, s in enumerate(rows):
        _t(ax, 61, 40.0 - 4.2 * k, s, size=T_SMALL)
    # a schematic loss distribution with its tail
    ox, oy, ow, oh = 128, 9.0, 32, 22
    xs = np.linspace(0.001, 1, 400)
    dens = xs ** 1.6 * np.exp(-xs * 9.0)
    dens = dens / dens.max()
    px, py = ox + xs * ow, oy + dens * oh
    var = 0.55
    tail = xs >= var
    ax.fill_between(px[tail], oy, py[tail], color="#cde2fb", linewidth=0, hatch="////", edgecolor="#3987e5")
    ax.plot(px, py, color=INK, linewidth=0.9)
    ax.plot([ox, ox + ow], [oy, oy], color=ARROW, linewidth=0.5)
    mean = float((xs * dens).sum() / dens.sum())
    for xv, lab, ls in ((mean, r"$\mathbb{E}[\Lambda]$", "-"), (var, r"$\mathrm{VaR}_\alpha$", (0, (2, 1.5)))):
        top = oy + np.interp(xv, xs, dens) * oh
        ax.plot([ox + xv * ow] * 2, [oy, top], color=INK2, linewidth=0.6, linestyle=ls)
        _t(ax, ox + xv * ow + 1.2, top + 1.2, lab, size=T_SMALL, ha="left", va="bottom",
           bbox=dict(boxstyle="square,pad=0.05", facecolor="#ffffff", edgecolor="none"))
    lx, ly = ox + 0.80 * ow, oy + 0.55 * oh
    _t(ax, lx, ly, r"$\mathrm{CVaR}_\alpha$:" "\n" r"mean of the worst" "\n" r"$1-\alpha$ of losses", size=5.5,
       ha="center", va="bottom", linespacing=1.2)
    tx = 0.70
    ax.plot([lx, ox + tx * ow], [ly - 0.4, oy + np.interp(tx, xs, dens) * oh * 0.5], color=INK2, linewidth=0.5)
    _t(ax, ox + ow, oy - 1.0, r"loss $\Lambda(x)$", size=T_SMALL, ha="right", va="top")


def draw(plt):
    fig = plt.figure(figsize=(W * figstyle.MM, H * figstyle.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_tasks(ax)
    panel_modes(ax)
    panel_pool(ax)
    panel_correlation(ax)
    panel_regime(ax)
    panel_objective(ax)
    # the couplings into the modes, and the plan into the programme
    _arrow(ax, (54.3, 93.0), (57.7, 93.0))
    _arrow(ax, (112.3, 109.0), (115.7, 109.0))
    _t(ax, 114.0, 110.2, r"$h_{im}$", size=5.0, ha="center", va="bottom", color=INK2)
    _arrow(ax, (115.7, 100.0), (112.3, 100.0))
    _t(ax, 114.0, 98.8, r"$\delta$", size=5.0, ha="center", va="top", color=INK2)
    _arrow(ax, (115.7, 78.0), (112.3, 78.0))
    _t(ax, 114.0, 76.8, "AI", size=5.0, ha="center", va="top", color=INK2)
    _arrow(ax, (85.0, 63.7), (85.0, 60.3))
    _t(ax, 86.2, 62.0, r"plan $x$", size=T_SMALL, va="center", color=INK2)
    _arrow(ax, (54.3, 30.0), (57.7, 30.0))
    return fig
