"""Stage 8 validation runs: V7, V8, V10, V13, the behaviour graphs and the MSER-5 warm-up check (ADR 0021,
decision 15, each fixed before its run).

Writes results/stage8-validation.csv (one row per checked quantity) and results/figures/stage8-*.png.
Synthetic instances (tests/sim_helpers.py) are reported in full. Calibrated instances report only what rule 6
allows: z-scores and simulation/MILP ratios (V7); rounds, mode changes, plan hashes and relative biases (V8);
cost per error against L_i (V13). Never a plan, an objective level, a policy's cost level or a comparison of
policies (ADR 0020, decision 9).

Usage (from the project root):
    python scripts/stage8_validation.py all            # every check, about 30-60 minutes on 8 cores
    python scripts/stage8_validation.py v7 v13         # some checks (their rows in the CSV are replaced)
    python scripts/stage8_validation.py warmup         # the MSER-5 warm-up check (R3)
    python scripts/stage8_validation.py all --quick    # a smoke test of the script (not a result)
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from sim_helpers import catalogue_instance, mixed_plan, plan, with_regime  # noqa: E402
from allocation import M0, M3, M4  # noqa: E402
from allocation.scenarios import evaluation  # noqa: E402
from allocation.data import build_instance  # noqa: E402
from simulation import covalidate as cv  # noqa: E402
from simulation import metrics  # noqa: E402
from simulation.config import build_config  # noqa: E402
from simulation.events import Variant  # noqa: E402
from simulation.run import ERROR_FREE, simulate  # noqa: E402
from simulation.scenarios import Scenario  # noqa: E402

OUT = ROOT / "results" / "stage8-validation.csv"
FIG = ROOT / "results" / "figures"
FIELDS = ["test", "instance", "config", "item", "statistic", "value", "bound", "pass", "note"]
ARMS = ("opus", "gemini", "luna")
QUANTITY = ["E1-02", "E2-04", "E3-04", "E3-08"]
REPS = dict(v7=10, v8=10, v10=30, v13=10, figures=10, warmup=30)
WARMUP_LOAD = 0.95                                     # R3: the high-load configuration's planned load (all M3)
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # categorical slots 1-3 of the reference palette
QUICK = False
ALWAYS_DEFINED = ("load", "delta_days", "expected_loss", "cvar_loss", "fixed", "J")    # V8 on calibrated instances (amendment)


# ---- workers (top level, so that they run in other processes) --------------------------------------
def monthly_summary(inst, modes, cfg, seed, scenario=None):
    res = simulate(inst, modes, cfg, scenario, seed=seed)
    return dict(C=res.total("all").copy(), L=(res.total("all") - res.total("none")).copy(),
                caught=res.stats["m3_caught"].sum(axis=1), wrong=res.stats["m3_wrong"].sum(axis=1),
                episode=res.episode_month.copy())


def bullwhip_summary(inst, modes, cfg, seed):
    keep = Variant("qty", keep=QUANTITY, propagate=False)
    res = simulate(inst, modes, cfg, seed=seed, variants=(keep, ERROR_FREE))
    d = metrics.error_bullwhip(res, "qty", "none")
    return d["omega2"].mean(axis=1)                    # per echelon, averaged over families


FUNCS = dict(v7=cv.v7_summary, cross=cv.crossflow_summary, j=cv.j_summary, v13=cv.v13_summary,
             monthly=monthly_summary, bullwhip=bullwhip_summary, warmup=cv.warmup_series)


def _run(job):
    name, args = job
    return FUNCS[name](*args)


# ---- helpers -------------------------------------------------------------------------------------
def row(test, instance, config, item, statistic, value, bound="", ok="", note=""):
    if isinstance(value, (float, np.floating)):
        value = f"{float(value):.10g}"
    if isinstance(bound, (float, np.floating)):
        bound = f"{float(bound):.10g}"
    return dict(test=test, instance=instance, config=config, item=item, statistic=statistic, value=value,
                bound=bound, **{"pass": "" if ok == "" else str(bool(ok))}, note=note)


def short(values=None):
    base = {"measured_months": 10, "shock_month": 3} if QUICK else {}
    return {**base, **(values or {})}


def reps(name):
    return 2 if QUICK else REPS[name]


def seeds(start, name):
    return [start + r for r in range(reps(name))]


MODE_PLANS = [("M0", 0), ("M1", 1), ("M2a", 2), ("M2b", 3), ("M3", 4), ("M4", 5)]


# ---- V7 --------------------------------------------------------------------------------------------
def run_v7(pmap):
    rows = []
    configs = [("synthetic", "probit-v2", catalogue_instance(801, scarcity=cv.V7_POOL), True),
               ("synthetic", "gamma-v2", catalogue_instance(801, scarcity=cv.V7_POOL, family="gamma"), True),
               ("synthetic", "probit-v1", catalogue_instance(801, scarcity=cv.V7_POOL, version="global"), True)]
    configs += [(f"calibrated-{a}", "probit-v2", replace(build_instance(a), s_pool=cv.V7_POOL), False) for a in ARMS]
    cfg = cv.v7_config(**short())
    for name, conf, inst, full in configs:
        samples, expected, counts = {}, {}, {}
        for label, m in MODE_PLANS:
            modes = plan(inst, m)
            out = pmap("v7", [(inst, modes, cfg, s) for s in seeds(7001, "v7")])
            samples[label] = np.concatenate(out)
            expected[label] = cv.v7_expected(inst, modes)
            counts[label] = cv.v7_expected_errors(inst, modes, samples[label].shape[0])
        result = cv.z_rows(samples, expected, counts)
        for r in result:
            pooled = r["item"] == "pooled"
            item = r["plan"] + ("/pooled" if pooled else "/" + inst.task_ids[r["item"]])
            ratio = r["mean"] / r["expected"] if r["expected"] else (1.0 if r["mean"] == 0 else float("inf"))
            note = f"months={r['months']}" + ("" if r["graded"] else f"; not graded: fewer than {cv.MIN_ERRORS} "
                                                                    "expected errors")
            ok = r["ok"] if r["graded"] else ""
            rows.append(row("V7", name, conf, item, "z", r["z"], r["bound"], ok, note))
            rows.append(row("V7", name, conf, item, "sim/milp", ratio))
            if not pooled:
                rows.append(row("V7", name, conf, item, "expected_errors", float(counts[r["plan"]][r["item"]])))
            if full:
                rows.append(row("V7", name, conf, item, "sim_mean", r["mean"]))
                rows.append(row("V7", name, conf, item, "milp_expected", r["expected"]))
        graded = [r for r in result if r["graded"]]
        n_ok = sum(bool(r["ok"]) for r in graded)
        worst = max(abs(r["z"]) / r["bound"] for r in graded)
        rows.append(row("V7", name, conf, "all", "graded_cells_passed", n_ok, len(graded), n_ok == len(graded),
                        f"not graded: {len(result) - len(graded)}"))
        print(f"V7 {name} {conf}: {n_ok}/{len(graded)} graded cells pass ({len(result) - len(graded)} not graded); "
              f"largest |z|/bound {worst:.2f}", flush=True)
    return rows


# ---- V8 --------------------------------------------------------------------------------------------
def run_v8(pmap):
    rows = []
    cfg = cv.v7_config(**short())
    instances = [("synthetic", catalogue_instance(802, scarcity=0.6), True)]
    instances += [(f"calibrated-{a}", build_instance(a), False) for a in ARMS]
    sd = seeds(8001, "v8")

    def runner(inst, modes, c, ss):
        return pmap("cross", [(inst, modes, c, s) for s in ss])

    for name, inst, full in instances:
        t0 = time.perf_counter()
        recs = cv.crossflow(inst, cfg, sd, runner, q=200 if QUICK else 1000, eval_q=1000 if QUICK else 10_000,
                            max_rounds=2 if QUICK else 10)
        converged = bool(recs and recs[-1].get("converged"))
        rows.append(row("V8", name, "probit-v2", "all", "rounds", len(recs), 10, "", f"converged={converged}"))
        for r in recs:
            if r.get("modes") is None:
                rows.append(row("V8", name, "probit-v2", f"round{r['round']}", "status", r["status"], "", False))
                continue
            it = f"round{r['round']}"
            rows.append(row("V8", name, "probit-v2", it, "plan_hash", r["hash"]))
            rows.append(row("V8", name, "probit-v2", it, "modes_changed", r["changed"]))
            rows.append(row("V8", name, "probit-v2", it, "s_pool_ratio", r["notes"]["s_pool_ratio"]))
            for k, v in cv.aggregation_bias(r).items():
                if full or k in ALWAYS_DEFINED:
                    rows.append(row("V8", name, "probit-v2", it, f"bias_{k}", v))
            if full:
                rows.append(row("V8", name, "probit-v2", it, "beta_shift", r["notes"]["beta_shift"], "", "",
                                f"clipped={r['notes']['clipped']}"))
            if full:
                for k in ("load", "delta_hat", "delta_mean", "catch", "expected_loss", "cvar_loss", "fixed", "J"):
                    rows.append(row("V8", name, "probit-v2", it, f"sim_{k}", r["realised"][k]))
                for k in ("load", "delta", "catch", "expected_loss", "cvar_loss", "fixed", "J"):
                    rows.append(row("V8", name, "probit-v2", it, f"milp_{k}", r["predicted"][k]))
        last = [r for r in recs if r.get("modes") is not None][-1]
        b = cv.aggregation_bias(last)
        shown = ", ".join(f"{k} {v:+.3f}" for k, v in b.items() if full or k in ALWAYS_DEFINED)
        print(f"V8 {name}: {len(recs)} rounds, converged={converged}, changes={[r.get('changed') for r in recs]}, "
              f"last-round bias: {shown} ({time.perf_counter() - t0:.0f} s)", flush=True)
        if full:
            # the synthetic P8 plans use neither M3 nor M4: their channels are measured on fixed plans
            sset = evaluation(inst, q=1000 if QUICK else 10_000, seed=2)
            for label, m in (("all-M3", M3), ("all-M4", M4)):
                modes = plan(inst, m)
                rec = dict(realised=cv.realised(runner(inst, modes, cfg, sd), inst, modes),
                           predicted=cv.predicted(inst, modes, sset))
                for k, v in cv.aggregation_bias(rec).items():
                    rows.append(row("V8", name, "probit-v2", f"fixed {label}", f"bias_{k}", v))
                for k in ("load", "delta_hat", "delta_mean", "catch", "expected_loss", "cvar_loss", "fixed", "J"):
                    rows.append(row("V8", name, "probit-v2", f"fixed {label}", f"sim_{k}", rec["realised"][k]))
                for k in ("load", "delta", "catch", "expected_loss", "cvar_loss", "fixed", "J"):
                    rows.append(row("V8", name, "probit-v2", f"fixed {label}", f"milp_{k}", rec["predicted"][k]))
                fb = cv.aggregation_bias(rec)
                print(f"V8 {name} fixed {label}: " + ", ".join(f"{k} {v:+.3f}" for k, v in fb.items()), flush=True)
    return rows


# ---- V10 -------------------------------------------------------------------------------------------
def run_v10(pmap):
    rows = []
    inst = catalogue_instance(803, scarcity=0.6)
    cfg = build_config(values=short())
    plans = [("all-M0", plan(inst, M0)), ("all-M3", plan(inst, M3)), ("mixed", mixed_plan(inst, seed=3))]
    R_list = (2,) if QUICK else (5, 10, 20, 30)
    for label, modes in plans:
        out = pmap("j", [(inst, modes, cfg, s) for s in seeds(10001, "v10")])
        bs = cv.bootstrap_halfwidth([o["C"] for o in out], [o["L"] for o in out], inst.lam, inst.alpha, R_list,
                                    B=200 if QUICK else 2000, seed=10)
        for b in bs:
            for k in ("J", "lo", "hi", "half", "rel_half"):
                rows.append(row("V10", "synthetic", "probit-v2", f"{label}/R={b['R']}", k, b[k]))
        print(f"V10 {label}: relative half-width " + ", ".join(f"R={b['R']}: {b['rel_half']:.4f}" for b in bs),
              flush=True)
    return rows


# ---- V13 -------------------------------------------------------------------------------------------
def run_v13(pmap):
    rows = []
    inst = replace(build_instance("opus"), s_pool=cv.V13_POOL)
    cfg = build_config(values=short())
    modes = plan(inst, M0)
    out = pmap("v13", [(inst, modes, cfg, s) for s in seeds(13001, "v13")])
    for r in cv.commensurability(out, inst):
        for k in ("cost_per_error", "half", "L", "ratio", "ratio_lo", "ratio_hi", "errors", "ratio_L", "ratio_L_lo",
                  "ratio_L_hi"):
            note = "L basis (ADR 0021, delegated review R1)" if k.startswith("ratio_L") else ""
            rows.append(row("V13", "calibrated-opus", "all-M0 s_pool=2", f"{r['task']}/{r['mechanism']}", k, r[k],
                            "[1/3, 3]" if k == "ratio" else "", (not r["flag"]) if k == "ratio" else "", note))
        print(f"V13 {r['task']} ({r['mechanism']}): cost per error / L = {r['ratio']:.2f} "
              f"[{r['ratio_lo']:.2f}, {r['ratio_hi']:.2f}]{'  FLAG' if r['flag'] else ''}; "
              f"L basis {r['ratio_L']:.2f} [{r['ratio_L_lo']:.2f}, {r['ratio_L_hi']:.2f}]", flush=True)
    return rows


# ---- warm-up by MSER-5 (ADR 0021) ----------------------------------------------
WARMUP_SERIES = ("rho", "stock_E1", "stock_E2", "stock_E3", "pipeline", "backorders_E1")


def run_warmup(pmap):
    """Rule R3, fixed before its first run: the V10 instance with all M0, all M3 and mixed plans, and all M3 with
    the pool sized for a planned load of 0.95; 30 replications; MSER-5 on the replication average of each daily
    series. Every truncation point at most S03 x 20 working days, and valid, confirms S03.

    Amendment after the first run (ADR 0021): a rejected point is met with more data (Hoad, Robinson &
    Davies 2010, author's version, p. 8), so the check runs S04 doubled (2 x 48 months), and a series still
    rejected is rerun with S04 x 4 and then x 8. The minimiser over the first half (d_half) is reported as a
    diagnostic for every rejected series."""
    rows = []
    inst = catalogue_instance(803, scarcity=0.6)
    cfg = build_config(values=short({"measured_months": 2 * int(build_config()["measured_months"])}))
    m3 = plan(inst, M3)
    hi = replace(inst, s_pool=inst.s_pool * cv.planned_load(inst, m3) / WARMUP_LOAD)
    configs = [("all-M0", inst, plan(inst, M0)), ("all-M3", inst, m3), ("mixed", inst, mixed_plan(inst, seed=3)),
               (f"all-M3 load {WARMUP_LOAD}", hi, plan(hi, M3))]
    limit = int(cfg["warmup_months"]) * int(cfg["days_per_month"])
    s04 = int(build_config()["measured_months"])
    worst, all_ok = 0, True
    for label, ins, modes in configs:
        out = pmap("warmup", [(ins, modes, cfg, s) for s in seeds(30001, "warmup")])
        load = cv.planned_load(ins, modes)
        rows.append(row("warmup", "synthetic", "probit-v2", f"{label}/planned load", "rho0", load))
        rejected = []
        for k in WARMUP_SERIES:
            avg = np.mean([o[k] for o in out], axis=0)
            res = cv.mser5(avg)
            ok = res["valid"] and res["truncation"] <= limit
            rows.append(row("warmup", "synthetic", "probit-v2", f"{label}/{k}", "mser5_truncation_days",
                            float(res["truncation"]), float(limit), ok,
                            f"S04 x2; batches={res['batches']}; d*={res['d']}; valid={res['valid']}; "
                            f"d_half={res['d_half']}"))
            print(f"warm-up {label} {k}: truncation {res['truncation']} days (valid {res['valid']}; "
                  f"first-half minimiser {5 * res['d_half']} days)", flush=True)
            if res["valid"]:
                all_ok &= ok
                worst = max(worst, res["truncation"])
            else:
                rejected.append(k)
        for factor in (4, 8):                          # a series still rejected: more data (R3 amendment)
            if not rejected:
                break
            longer = build_config(values=short({"measured_months": factor * s04}))
            out = pmap("warmup", [(ins, modes, longer, s) for s in seeds(30001, "warmup")])
            still = []
            for k in rejected:
                avg = np.mean([o[k] for o in out], axis=0)
                res = cv.mser5(avg)
                ok = res["valid"] and res["truncation"] <= limit
                rows.append(row("warmup", "synthetic", "probit-v2", f"{label}/{k}", "mser5_truncation_days",
                                float(res["truncation"]), float(limit), ok,
                                f"S04 x{factor}; batches={res['batches']}; d*={res['d']}; valid={res['valid']}; "
                                f"d_half={res['d_half']}"))
                print(f"warm-up {label} {k} (S04 x{factor}): truncation {res['truncation']} days "
                      f"(valid {res['valid']}; first-half minimiser {5 * res['d_half']} days)", flush=True)
                if res["valid"]:
                    all_ok &= ok
                    worst = max(worst, res["truncation"])
                else:
                    still.append(k)
            rejected = still
        for k in rejected:                             # unresolved after S04 x 8: reported, not passed
            all_ok = False
            rows.append(row("warmup", "synthetic", "probit-v2", f"{label}/{k}", "unresolved", 1.0, "", False,
                            "rejected at S04 x 2, x 4 and x 8"))
    rows.append(row("warmup", "synthetic", "probit-v2", "all", "largest_truncation_days", float(worst), float(limit),
                    all_ok, f"S03 = {int(cfg['warmup_months'])} months confirmed" if all_ok else "S03 to be raised (R3)"))
    return rows


# ---- behaviour graphs ------------------------------------------------------------------------------
def _style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(FIG / f"stage8-{name}.png", dpi=200, facecolor=SURFACE)


def run_figures(pmap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    inst = catalogue_instance(804, scarcity=0.6)
    cfg = build_config(values=short())
    warm = int(cfg["warmup_months"])
    start = warm + int(cfg["shock_month"])

    # warm-up: monthly cost of the policy chain, averaged over replications, from the initial state
    out = pmap("monthly", [(inst, mixed_plan(inst, seed=3), cfg, s) for s in seeds(20001, "figures")])
    C = np.mean([o["C"] for o in out], axis=0)
    ma = np.convolve(C, np.ones(3) / 3, mode="valid")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(np.arange(C.size), C / 1e3, color=SERIES[0], linewidth=1.2, label="monthly cost (mean of replications)")
    ax.plot(np.arange(1, C.size - 1), ma / 1e3, color=INK, linewidth=2, label="3-month moving average")
    ax.axvline(warm - 0.5, color=INK2, linestyle="--", linewidth=1)
    ax.text(warm - 0.3, ax.get_ylim()[1], " end of warm-up", color=INK2, fontsize=8, va="top")
    _style(ax, "Warm-up: monthly total cost from the initial state, mean of replications (synthetic)", "month",
           "cost (thousands)")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, "warmup")
    plt.close(fig)
    meas = C[warm:].mean()
    rows.append(row("behaviour", "synthetic", "warm-up", "months 0-2 vs measured", "relative difference",
                    C[:3].mean() / meas - 1))
    rows.append(row("behaviour", "synthetic", "warm-up", f"months {warm - 3}-{warm - 1} vs measured", "relative difference",
                    C[warm - 3:warm].mean() / meas - 1))

    # shortage: realised load and review quality, M3-heavy plan
    res = simulate(inst, plan(inst, M3), cfg, Scenario("shortage"), seed=20101)
    p = res.pools[0]
    dpm = int(cfg["days_per_month"])
    days = np.arange(p["rho"].size) / dpm
    k = int(cfg["shock_months"])
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    for ax, key, lab, col in ((axes[0], "rho", "realised load rho_t", SERIES[0]),
                              (axes[1], "delta", "review quality delta_t", SERIES[1])):
        ax.plot(days, p[key], color=col, linewidth=1)
        ax.axvspan(start, start + k, color=GRID, alpha=0.8, linewidth=0)
        _style(ax, lab, "month" if key == "delta" else "", key)
    axes[0].set_title("Reviewer shortage (shaded months), M3-heavy plan (synthetic)",
                      color=INK, fontsize=10, loc="left")
    _save(fig, "shortage")
    plt.close(fig)
    d = p["delta"].reshape(-1, dpm).mean(axis=1)
    before, during, after = d[start - 12:start].mean(), d[start:start + k].mean(), d[start + k + 3:].mean()
    rows.append(row("behaviour", "synthetic", "shortage", "delta during vs before", "difference", during - before,
                    "< 0", during < before))
    rows.append(row("behaviour", "synthetic", "shortage", "delta after vs before", "difference", after - before))

    # regime: monthly loss and M3 catch rate around the episode
    rinst = with_regime(catalogue_instance(805, scarcity=0.6), chi=0.3)
    out = pmap("monthly", [(rinst, plan(rinst, M3), cfg, s, Scenario("regime")) for s in seeds(20201, "figures")])
    L = np.mean([o["L"] for o in out], axis=0)
    catch = np.sum([o["caught"] for o in out], axis=0) / np.maximum(np.sum([o["wrong"] for o in out], axis=0), 1)
    ep = out[0]["episode"]
    months = np.arange(L.size)
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    axes[0].plot(months[warm:], L[warm:] / 1e3, color=SERIES[0], linewidth=2)
    axes[1].plot(months[warm:], catch[warm:], color=SERIES[1], linewidth=2)
    for ax in axes:
        for mo in np.flatnonzero(ep):
            ax.axvspan(mo - 0.5, mo + 0.5, color=GRID, alpha=0.8, linewidth=0)
    _style(axes[0], "Regime change (shaded episode): error-attributable loss, mean of replications (synthetic)", "",
           "loss (thousands)")
    _style(axes[1], "M3 catch rate", "month", "catch rate")
    _save(fig, "regime")
    plt.close(fig)
    norm_m = ~ep & (months >= warm)
    rows.append(row("behaviour", "synthetic", "regime", "loss episode vs normal", "ratio",
                    L[ep].mean() / L[norm_m].mean(), "> 1", L[ep].mean() > L[norm_m].mean()))
    rows.append(row("behaviour", "synthetic", "regime", "catch episode vs normal", "difference",
                    catch[ep].mean() - catch[norm_m].mean(), "< 0", catch[ep].mean() < catch[norm_m].mean()))

    # orders: weekly orders by echelon against demand, one family, policy and error-free chains
    res = simulate(inst, mixed_plan(inst, seed=3), cfg, seed=20301)
    W = res.demand.shape[0]
    w = np.arange(W - 40, W)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, var, title in ((axes[0], "all", "policy chain"), (axes[1], "none", "error-free chain")):
        ax.plot(w, res.demand[w, 0], color=INK2, linewidth=1.5, linestyle="--", label="end-customer demand")
        for e, col in enumerate(SERIES):
            ax.plot(w, res.chains[var].orders[w, e, 0], color=col, linewidth=2, label=f"orders of E{e + 1}")
        _style(ax, f"Weekly orders, family 1: {title}", "week", "units")
    axes[0].legend(fontsize=8, frameon=False)
    _save(fig, "orders")
    plt.close(fig)

    # error bullwhip against the human error of the quantity tasks (their errors only)
    base = catalogue_instance(806, scarcity=2.0)
    q_idx = [base.task_ids.index(t) for t in QUANTITY]
    mults = (0.0, 1.0) if QUICK else (0.0, 0.5, 1.0, 2.0, 4.0)
    means = []
    for mlt in mults:
        eH = base.eH.copy()
        eH[q_idx] = np.minimum(1.0, eH[q_idx] * mlt)
        bi = replace(base, eH=eH)
        out = pmap("bullwhip", [(bi, plan(bi, M0), cfg, s) for s in seeds(20401, "figures")])
        means.append(np.mean(out, axis=0))
        for e in range(3):
            rows.append(row("behaviour", "synthetic", "error bullwhip", f"x{mlt}/E{e + 1}", "omega2 difference",
                            means[-1][e]))
    means = np.array(means)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for e, col in enumerate(SERIES):
        ax.plot(mults, means[:, e], color=col, linewidth=2, marker="o", markersize=5, label=f"E{e + 1}")
    _style(ax, "Error-caused bullwhip against the error rate of the quantity tasks (synthetic)", "multiplier of the quantity tasks' error",
           "omega2(errors) - omega2(error-free)")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, "error-bullwhip")
    plt.close(fig)
    zero = bool(np.all(means[0] == 0.0))
    mono = bool(np.all(np.diff(means, axis=0) >= 0))
    rows.append(row("behaviour", "synthetic", "error bullwhip", "zero at multiplier 0", "max abs", np.abs(means[0]).max(),
                    "= 0", zero))
    rows.append(row("behaviour", "synthetic", "error bullwhip", "non-decreasing in the multiplier", "min step",
                    np.diff(means, axis=0).min(), ">= 0", mono))
    print(f"figures: warm-up, shortage (delta during-before {during - before:+.3f}), regime, orders, "
          f"error bullwhip (zero at 0: {zero}; non-decreasing: {mono})", flush=True)
    return rows


# ---- main --------------------------------------------------------------------------------------------
STEPS = dict(v7=run_v7, v8=run_v8, v10=run_v10, v13=run_v13, figures=run_figures, warmup=run_warmup)
TESTS = dict(v7="V7", v8="V8", v10="V10", v13="V13", figures="behaviour", warmup="warmup")


def main():
    global QUICK
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("steps", nargs="+", choices=list(STEPS) + ["all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="smoke test: two replications, ten measured months")
    args = ap.parse_args()
    QUICK = args.quick
    steps = list(STEPS) if "all" in args.steps else args.steps
    out_path = OUT.with_name("stage8-validation-quick.csv") if QUICK else OUT
    rows, t0 = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(QUICK,)) as ex:
        def pmap(name, arglist):
            return list(ex.map(_run, [(name, a) for a in arglist]))
        for s in steps:
            ts = time.perf_counter()
            rows += STEPS[s](pmap)
            rows.append(row("meta", "", "", s, "seconds", round(time.perf_counter() - ts, 1)))
    import numpy, scipy  # noqa: E401
    rows.append(row("meta", "", "", "environment", "versions", f"python {platform.python_version()}; numpy "
                    f"{numpy.__version__}; scipy {scipy.__version__}", "", "", f"workers={args.workers}"))
    keep = []
    if out_path.exists():
        done = {TESTS[s] for s in steps}
        with open(out_path, encoding="utf-8", newline="") as f:
            keep = [r for r in csv.DictReader(f) if r["test"] not in done
                    and not (r["test"] == "meta" and (r["item"] in steps or r["item"] == "environment"))]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(keep + rows)
    print(f"wrote {out_path.relative_to(ROOT)} ({len(keep) + len(rows)} rows) in {time.perf_counter() - t0:.0f} s")


def _init(quick):
    global QUICK
    QUICK = quick


if __name__ == "__main__":
    main()
