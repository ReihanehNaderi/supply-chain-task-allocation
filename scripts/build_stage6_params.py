"""Build the Stage 6 parameter tables: base, low and high for every model parameter (ADR 0019).

Applies ADR 0019 mechanically:
- rules 3-4 (base and range; widening for few or transferred values);
- rule 5 (AI parameters at the ceiling);
- rule 9 (USD to EUR at the ECB reference rate of the data year);
- decisions 12-13 (the reviewer of ADR 0015 amendment 1; bounds, units, arms, var(D), chi, kappa,
  time per case, tasks without an archetype).

Inputs (all public):
  data/raw/stage6-sources.csv              extracted values (only eligible rows with role calibration
                                           set values; decision 12 defines the robustness case)
  data/raw/stage6-assumptions.csv          every assumption, with its reasoning
  data/raw/stage4-values.csv               Stage 4 tiers and global values (carried over as assumptions)
  data/raw/task-catalogue.csv              tasks, decision types, tiers, feasible modes
  data/raw/ecb-usd-eur-2026.csv            ECB daily reference rates, USD per EUR, 2026 to date
  data/calibrated_params/stage5-*.csv      Stage 5 measured values
  data/instances/*.jsonl                   archetype variant -> catalogue tasks (the Stage 5 instances)
  results/experiment_logs/20261114T102748-main-scored.jsonl   for the within-A1 cross-vendor phi

Outputs (data/calibrated_params/):
  stage6-parameters.csv        parameter x scope (x arm): base, low, high, unit, provenance, rule, value ids
  stage6-task-parameters.csv   the 35 tasks x parameters (x arm), what Stage 7 reads
  stage6-sweeps.csv            one-at-a-time ranges, two-way grids and the robustness scenario

Usage (from the project root):
    python scripts/build_stage6_params.py           # write the outputs
    python scripts/build_stage6_params.py --check   # rebuild in memory, compare, exit 1 on a difference
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw")
CAL = Path("data/calibrated_params")
SOURCES = RAW / "stage6-sources.csv"
ASSUMPTIONS = RAW / "stage6-assumptions.csv"
STAGE4 = RAW / "stage4-values.csv"
CATALOGUE = RAW / "task-catalogue.csv"
ECB = RAW / "ecb-usd-eur-2026.csv"
INSTANCES = Path("data/instances")
SCORED = Path("results/experiment_logs/20261114T102748-main-scored.jsonl")
OUT_PARAMS = CAL / "stage6-parameters.csv"
OUT_TASKS = CAL / "stage6-task-parameters.csv"
OUT_SWEEPS = CAL / "stage6-sweeps.csv"

LLM_ARMS = ["anthropic/claude-opus-5.5@anthropic", "google/gemini-3.8-flash@google-ai-studio",
            "openai/gpt-6-luna@openai"]
GRADE_RANK = {"S": 0, "A": 1, "T": 2}
PI_FRONTIER_SOURCES = ("SupChain-Bench", "ERPBench", "SOP-Bench", "CRMArena-Pro", "Prucha")  # decision 13
A4_TYPES = ("data-capture", "document-generation")
STALENESS_TASKS = {  # stage5-staleness.csv case -> catalogue tasks (the A2 instances)
    "cn-split": None, "policy-returns": None, "policy-tolerance": None}
M4_BORROW = {"A3": "A3", "A4": "A3", "A8": "A3", "A5": "A5", "A6": "A5", "A7": "A5", "A1": "A5"}  # decision 13
ANCHORED = {"E1-01": ("A1", "post_cutoff", "judgement"), "E3-03": ("A1", "post_cutoff", "judgement"),
            "E3-11": ("A1", "post_cutoff", "judgement"), "E3-05": ("A5", "allocate", "allocation")}
FAMILY_NOTE = {"var_D": "; Gamma sensitivity family only", "var_S": "; Gamma sensitivity family only",
               "rho_D": "; probit base family (ADR 0015 amendment 2)",
               "rho_S": "; probit base family (ADR 0015 amendment 2)"}
PARAM_FIELDS = ["param", "scope_type", "scope", "arm", "base", "low", "high", "unit", "provenance", "rule",
                "value_ids", "flags", "note"]
TASK_FIELDS = ["task_id", "param", "arm", "base", "low", "high", "unit", "provenance", "derived_from", "flags"]
SWEEP_FIELDS = ["sweep_id", "kind", "param_1", "scope_1", "arm_1", "levels_1", "param_2", "scope_2", "levels_2",
                "note"]


# ----------------------------------------------------------------------------------------- helpers
def fmt(x) -> str:
    if x is None or x == "":
        return ""
    if isinstance(x, str):
        return x
    return f"{x:.6g}"


def truthy(v) -> bool:
    return v in (True, "True", "true", 1, "1")


def widen(x: float, up: bool, prob: bool) -> float:
    """Factor 2 on one side: on the odds scale for probabilities, multiplicatively otherwise (rule 3)."""
    if prob:
        if x <= 0 or x >= 1:
            return x
        o = x / (1 - x)
        o = o * 2 if up else o / 2
        return o / (1 + o)
    return x * 2 if up else x / 2


def rule3(points, lows=(), highs=(), prob=True, floor=None, cap=None, low_cands=None, high_cands=None):
    """ADR 0019 rule 3 with decision 13 (bounds).

    points: [(value, grade, value_id)]; lows/highs: lower/upper bounds [(value, value_id)].
    low_cands/high_cands override the candidates for low/high (used for unit conversions).
    """
    flags = []
    vids = [v for _, _, v in points] + [v for _, v in lows] + [v for _, v in highs]
    if points:
        vals = [p for p, _, _ in points]
        if len(points) >= 3:
            best = min(GRADE_RANK[g] for _, g, _ in points)
            base = statistics.median([p for p, g, _ in points if GRADE_RANK[g] == best])
            if best > min(GRADE_RANK.values()):
                flags.append(f"base-grade-{[k for k, r in GRADE_RANK.items() if r == best][0]}")
        else:
            base = statistics.fmean(vals)
        low = min((low_cands if low_cands is not None else vals) + [b for b, _ in lows])
        high = max((high_cands if high_cands is not None else vals) + [b for b, _ in highs])
        do_widen = len(points) < 3 or all(g == "T" for _, g, _ in points)
    else:
        inner_lo = max(b for b, _ in lows) if lows else None
        inner_hi = min(b for b, _ in highs) if highs else None
        base = statistics.fmean([x for x in (inner_lo, inner_hi) if x is not None])
        low = min([b for b, _ in lows] or [base])
        high = max([b for b, _ in highs] or [base])
        do_widen = True
        flags.append("bounds-only")
    if do_widen:
        low, high = widen(low, False, prob), widen(high, True, prob)
        flags.append("widened-x2")
    if floor is not None:
        low, base = max(low, floor), max(base, floor)
    if cap is not None:
        high, base = min(high, cap), min(base, cap)
    low, high = min(low, base), max(high, base)
    return dict(base=base, low=low, high=high, flags=flags, vids=vids)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def bvn_cdf(h: float, k: float, rho: float) -> float:
    """P(X <= h, Y <= k) for standard bivariate normal with correlation rho (deterministic quadrature)."""
    from scipy.integrate import quad
    from scipy.stats import norm
    if rho >= 1.0:
        return float(norm.cdf(min(h, k)))
    s = math.sqrt(1.0 - rho * rho)
    val, _ = quad(lambda x: norm.pdf(x) * norm.cdf((k - rho * x) / s), -math.inf, h, epsabs=1e-13, epsrel=1e-12)
    return float(val)


def tetrachoric(phi: float, e1: float, e2: float) -> float:
    """Latent correlation of the probit model that reproduces the phi of two binary errors (ADR 0015 am. 2)."""
    from scipy.optimize import brentq
    from scipy.stats import norm
    h, k = float(norm.ppf(e1)), float(norm.ppf(e2))
    sd = math.sqrt(e1 * (1 - e1) * e2 * (1 - e2))
    f = lambda r: (bvn_cdf(h, k, r) - e1 * e2) / sd - phi  # noqa: E731
    return float(brentq(f, 0.0, 0.999999, xtol=1e-12))


def rho_from_cv2(cv2: float, e: float) -> float:
    """Loading rho with Var(p)/e^2 = cv2 for p = Phi((Phi^-1(e) + sqrt(rho) X) / sqrt(1 - rho)).

    E[p^2] = P(two cases err) = Phi_2(a, a; rho) with a = Phi^-1(e).
    """
    from scipy.optimize import brentq
    from scipy.stats import norm
    if cv2 <= 0:
        return 0.0
    h = float(norm.ppf(e))
    f = lambda r: (bvn_cdf(h, h, r) - e * e) / (e * e) - cv2  # noqa: E731
    return float(brentq(f, 0.0, 0.999999, xtol=1e-12))


def read(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8")))


# ----------------------------------------------------------------------------------------- inputs
def load():
    src = read(SOURCES)
    cal = [r for r in src if r["eligible"].startswith("yes") and r["role"] == "calibration"]
    by_sym = defaultdict(list)
    for r in cal:
        by_sym[r["symbol"]].append(r)
    asm = {r["id"]: r for r in read(ASSUMPTIONS)}
    rates = [float(r["OBS_VALUE"]) for r in read(ECB) if r.get("OBS_VALUE")]
    variant_tasks = defaultdict(set)
    for f in sorted(INSTANCES.glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            rec = json.loads(line)
            variant_tasks[(rec["archetype"], rec["variant"])] |= set(rec.get("tasks", []))
    return dict(src=src, by_sym=by_sym, asm=asm, usd_per_eur=statistics.fmean(rates), n_rates=len(rates),
                stage4=read(STAGE4), catalogue=read(CATALOGUE), variant_tasks=variant_tasks,
                err=read(CAL / "stage5-error-rates.csv"), m4=read(CAL / "stage5-m4.csv"),
                stale=read(CAL / "stage5-staleness.csv"))


def pts(rows):
    out_p, out_l, out_h = [], [], []
    for r in rows:
        v = float(r["value"])
        if r["bound"] == "lower":
            out_l.append((v, r["value_id"]))
        elif r["bound"] == "upper":
            out_h.append((v, r["value_id"]))
        else:
            out_p.append((v, r["grade"], r["value_id"]))
    return out_p, out_l, out_h


def a(asm, aid):
    r = asm[aid]
    return float(r["base"]), float(r["low"]), float(r["high"])


# ----------------------------------------------------------------------------------------- build
def build(D):
    P = []  # parameter rows

    def add(param, scope_type, scope, base, low, high, unit, prov, rule, vids="", flags=(), note="", arm=""):
        P.append(dict(param=param, scope_type=scope_type, scope=scope, arm=arm, base=fmt(base), low=fmt(low),
                      high=fmt(high), unit=unit, provenance=prov, rule=rule,
                      value_ids=" ".join(vids) if isinstance(vids, (list, tuple)) else vids,
                      flags=" ".join(flags), note=note))

    asm, by = D["asm"], D["by_sym"]

    # --- reviewer (ADR 0019 decision 12; ADR 0015 amendment 1)
    p, lo, hi = pts(by["beta0"])
    r = rule3(p, lo, hi, prob=True, floor=0.0)
    add("beta0", "global", "reviewer", r["base"], r["low"], r["high"], "probability", "sourced", "rule 3",
        r["vids"], r["flags"], "deference at normal load: 1 - (right with the wrong AI)/(right alone)")
    rho_n = a(asm, "A33")[0]
    s_points = []
    for row in by["s"]:
        v = float(row["value"])
        if row["value_id"] == "V026":  # catch-rate drop 0.166 from a catch rate of 0.90 when load doubles
            v = (v / 0.90) / rho_n
        s_points.append((v, row["grade"], row["value_id"]))
    r = rule3(s_points, prob=False, floor=0.0)
    add("s", "global", "reviewer", r["base"], r["low"], r["high"], "rise of deference per unit load", "sourced",
        "rule 3; decision 12 conversion with rho_normal (A33)", r["vids"] + ["A33"], r["flags"],
        "V026: relative fall of the catch rate (0.166/0.90) per doubling of load, at normal load rho = 0.5")
    p, lo, hi = pts(by["m"])
    r = rule3(p, lo, hi, prob=False, floor=1.0)
    add("m", "global", "reviewer", r["base"], r["low"], r["high"], "ratio", "sourced", "rule 3, floored at 1",
        r["vids"], r["flags"], "reviewer error on AI-error cases is m times the reviewer's own error q_i")
    for aid, prm, unit in (("A31", "rho0", "share of pool capacity"), ("A32", "beta_max", "probability"),
                           ("A34", "var_S", "variance (mean 1)"), ("A30", "mu_frac", "share of h0 per agent case")):
        b, l, h = a(asm, aid)
        add(prm, "global", asm[aid]["scope"], b, l, h, unit, "assumption", "rule 4 (assumptions file)", [aid])

    # robustness reviewer (decision 12): global r0 from the AI-review rows; global o from the S-grade o rows
    pre = [x for x in D["src"] if x["symbol"] == "r0" and x["role"] == "prespecified"
           and x["eligible"].startswith("yes")]
    r = rule3([(float(x["value"]), x["grade"], x["value_id"]) for x in pre], prob=True)
    add("r0_robustness", "scenario", "pre-specified reviewer", r["base"], r["low"], r["high"], "probability",
        "sourced", "rule 3 on the AI-review rows (decision 12)", r["vids"], r["flags"])
    o_s = [x for x in D["src"] if x["symbol"] == "o" and x["grade"] == "S" and x["eligible"].startswith("yes")]
    o_vals = [float(x["value"]) for x in o_s]
    add("o_robustness", "scenario", "pre-specified reviewer", statistics.median(o_vals), min(o_vals), max(o_vals),
        "probability", "sourced", "median of the S-grade o rows (decision 12; rule 3 closest domain)",
        [x["value_id"] for x in o_s])

    # --- human time and error by decision type (decision 13)
    types = sorted({t["decision_type"] for t in D["catalogue"]})
    asm_by = defaultdict(dict)
    for aid, row in asm.items():
        asm_by[(row["symbol"], row["scope"])] = aid
    t_entry = rule3(pts([x for x in by["h0"] if x["unit"] == "hours per entered field"])[0], prob=False)
    t_check = rule3(pts(by["hR_entry"])[0], prob=False)
    keying = [x for x in by["eH_entry"]]
    erp_task = [x for x in by["eH"] if "ERP record task" in x["scope"]]
    for dt in types:
        if dt in A4_TYPES:
            kb, kl, kh = a(asm, asm_by[("k", dt)])
            add("k", "decision_type", dt, kb, kl, kh, "fields per case", "assumption", "decision 13",
                [asm_by[("k", dt)]])
            pk = [(float(x["value"]), x["grade"], x["value_id"]) for x in keying]
            pts_case = [(1 - (1 - v) ** kb, g, i) for v, g, i in pk]
            low_c = [1 - (1 - v) ** kl for v, _, _ in pk]
            high_c = [1 - (1 - v) ** kh for v, _, _ in pk]
            _, elo, ehi = pts(erp_task)
            r = rule3(pts_case, elo, ehi, prob=True, low_cands=low_c, high_cands=high_c)
            add("eH", "decision_type", dt, r["base"], r["low"], r["high"], "errors per case", "sourced+assumption",
                "rule 3; per field converted with k (decision 13)", r["vids"] + [asm_by[("k", dt)]], r["flags"],
                "e_case = 1 - (1 - p)^k; ERPBench per-task rows as upper bounds")
            ob, ol, oh = a(asm, asm_by[("h0_overhead", dt)])
            add("h0", "decision_type", dt, kb * t_entry["base"] + ob / 60, kl * t_entry["low"] + ol / 60,
                kh * t_entry["high"] + oh / 60, "hours per case", "sourced+assumption",
                "decision 13: k x keying time + overhead", t_entry["vids"] + [asm_by[("k", dt)],
                                                                           asm_by[("h0_overhead", dt)]],
                t_entry["flags"])
            rb, rl, rh = a(asm, asm_by[("hR_overhead", dt)])
            add("hR", "decision_type", dt, kb * t_check["base"] + rb / 60, kl * t_check["low"] + rl / 60,
                kh * t_check["high"] + rh / 60, "hours per case", "sourced+assumption",
                "decision 13: k x checking time + overhead", t_check["vids"] + [asm_by[("k", dt)],
                                                                             asm_by[("hR_overhead", dt)]],
                t_check["flags"])
        elif dt == "classification":
            p, lo, hi = pts([x for x in by["eH"] if "classification" in x["scope"]])
            r = rule3(p, lo, hi, prob=True)
            add("eH", "decision_type", dt, r["base"], r["low"], r["high"], "errors per case", "sourced", "rule 3",
                r["vids"], r["flags"], "detected misclassifications of official BTI classifiers (a lower bound "
                "for a trader's classifier)")
        if dt not in A4_TYPES and dt != "classification":
            aid = asm_by[("eH", dt)]
            b, l, h = a(asm, aid)
            add("eH", "decision_type", dt, b, l, h, "errors per case", "assumption", "rule 4", [aid])
        if dt not in A4_TYPES and ("h0", dt) in asm_by:
            aid = asm_by[("h0", dt)]
            b, l, h = a(asm, aid)
            add("h0", "decision_type", dt, b / 60, l / 60, h / 60, "hours per case", "assumption", "rule 4", [aid])
    for tid in ("E2-07", "E3-06", "E3-07"):
        aid = asm_by[("h0", tid)]
        b, l, h = a(asm, aid)
        add("h0", "task", tid, b / 60, l / 60, h / 60, "hours per case", "assumption", "rule 4", [aid])
    p, lo, hi = pts(by["hR_ratio"])
    r = rule3(p, lo, hi, prob=False)
    add("hR_ratio", "global", "decision types other than A4", r["base"], r["low"], r["high"], "ratio to h0",
        "sourced", "rule 3", r["vids"], r["flags"], "review time with AI as a share of the manual time")

    # --- AI parameters per arm (rule 5; decision 13)
    eur = D["usd_per_eur"]
    a1_auroc = {x["arm"]: float(x["auroc"]) for x in D["err"]
                if x["archetype"] == "A1" and x["variant"] == "post_cutoff" and x["arm"] in LLM_ARMS}
    a_lo_rule, a_base_rule, a_hi_rule = 0.5, min(a1_auroc.values()), max(a1_auroc.values())
    ai = {}  # (arm, archetype, variant) -> dict of params
    for x in D["err"]:
        arch, var, arm = x["archetype"], x["variant"], x["arm"]
        if arch == "A1" and var != "post_cutoff":
            continue
        e, lo_ci, hi_ci = float(x["error_rate"]), float(x["ci_low"]), float(x["ci_high"])
        scope = f"{arch} {var}"
        if arch == "A1":
            add("eAI", "variant", scope, e, lo_ci, hi_ci, "errors per case", "measured", "Stage 5 point and Wilson CI",
                "stage5-error-rates.csv", arm=arm)
            ev = (e, lo_ci, hi_ci)
        else:
            add("eAI", "variant", scope, e, 0.0, hi_ci, "errors per case", "measured",
                "rule 5: base the point, low 0, high the Wilson upper bound", "stage5-error-rates.csv",
                ["ceiling-rule5"], arm=arm)
            ev = (e, 0.0, hi_ci)
        if x["auroc"] != "NR":
            av = (float(x["auroc"]), float(x["auroc_low"]), float(x["auroc_high"]))
            add("A", "variant", scope, *av, "AUROC", "measured", "Stage 5 point and bootstrap CI",
                "stage5-error-rates.csv", arm=arm)
        else:
            av = (a_base_rule, a_lo_rule, a_hi_rule)
            add("A", "variant", scope, *av, "AUROC", "measured", "rule 5: 0.50 to the highest A1 AUROC, base the "
                "lowest A1 AUROC", "stage5-error-rates.csv", ["NR-rule5"], arm=arm)
        c = float(x["mean_cost_usd"]) / eur
        add("cAI", "variant", scope, c, c, c, "EUR per case", "measured",
            f"Stage 5 mean cost, USD / {eur:.4f} (ECB 2026 to date, rule 9)", "stage5-error-rates.csv ecb-usd-eur-2026.csv",
            arm=arm)
        n = int(x["n"])
        ai[(arm, arch, var)] = dict(eAI=ev, A=av, cAI=(c, c, c), n=n, k=int(x["errors"]))

    # agent parameters (decision 13)
    pi_lit = [x for x in by["pi"] if any(s in x["source"] for s in PI_FRONTIER_SOURCES)]
    pi_low = min(float(x["value"]) for x in pi_lit)
    eA_lit = max(float(x["value"]) for x in by["eA"])
    kap_hi_lit = max(float(x["value"]) for x in by["kappa"] if x["bound"] == "upper")
    m4 = {}
    for x in D["m4"]:
        arm, arch = x["arm"], x["archetype"]
        piv = (float(x["pi"]), pi_low, float(x["pi_high"]))
        eav = (float(x["e_A"]), float(x["e_A_low"]), max(float(x["e_A_high"]), eA_lit))
        kb = float(x["kappa_cost_ratio"])
        kav = (kb, 1.0, max(2 * kb, kap_hi_lit))
        scope = f"{arch} (measured)"
        add("pi", "archetype", scope, *piv, "probability", "measured",
            "decision 13: Stage 5 point; low the smallest frontier literature lower bound", "stage5-m4.csv " +
            " ".join(x2["value_id"] for x2 in pi_lit), arm=arm)
        add("eA", "archetype", scope, *eav, "errors per completed case", "measured",
            "decision 13: Stage 5 point; high the larger of the Wilson bound and ERPBench",
            "stage5-m4.csv " + " ".join(x2["value_id"] for x2 in by["eA"]), arm=arm)
        add("kappa", "archetype", scope, *kav, "multiple of cAI", "measured",
            "decision 13: Stage 5 ratio; low 1; high max(2 x base, Wang et al.)",
            "stage5-m4.csv " + " ".join(x2["value_id"] for x2 in by["kappa"]), arm=arm)
        m4[(arm, arch)] = dict(pi=piv, eA=eav, kappa=kav)

    # regime change: staleness per arm and case (Stage 5, A2)
    case_tasks = {}
    for (arch, var), tasks in D["variant_tasks"].items():
        if arch == "A2":
            case_tasks[var.rsplit("-", 1)[0]] = sorted(tasks)
    stale = {}
    for x in D["stale"]:
        e = 1 - float(x["new_rule_share"])
        add("eAI_regime", "case", f"{x['case']} {x['condition']}", e, e, e, "errors per case", "measured",
            "Stage 5 A2: 1 - share applying the new rule", "stage5-staleness.csv", arm=x["arm"])
        stale[(x["arm"], x["case"], x["condition"])] = e

    # var(D) (decision 13): within-A1 cross-vendor phi from the scored log
    a1 = defaultdict(dict)
    for line in open(SCORED, encoding="utf-8"):
        rec = json.loads(line)
        if (rec.get("archetype") == "A1" and rec.get("variant") == "post_cutoff"
                and int(rec.get("repetition", 0)) == 0 and rec.get("arm") in LLM_ARMS
                and not truthy(rec.get("failed"))):
            a1[rec["instance_id"]][rec["arm"]] = truthy(rec.get("correct"))
    # Spiro (2026) correlates continuous signed errors p - o, which share the outcome term o; it has no
    # equivalent on the binary-error scale and is reported as a consistency check only (ADR 0015 amendment 2,
    # correcting decision 13's reading of it)
    spiro_row = next(x for x in D["src"] if x["symbol"] == "corr" and x["eligible"].startswith("yes"))
    spiro = float(spiro_row["value"])
    best = best_r = None
    rates = {}
    for x in LLM_ARMS:
        vals = [v[x] for v in a1.values() if x in v]
        rates[x] = sum(not u for u in vals) / len(vals)
    for i, x in enumerate(LLM_ARMS):
        for y in LLM_ARMS[i + 1:]:
            sh = [(v[x], v[y]) for v in a1.values() if x in v and y in v]
            n = len(sh)
            w1 = sum(not u for u, _ in sh) / n
            w2 = sum(not v for _, v in sh) / n
            both = sum((not u) and (not v) for u, v in sh) / n
            phi = (both - w1 * w2) / math.sqrt(w1 * (1 - w1) * w2 * (1 - w2))
            sd = math.sqrt(w1 * (1 - w1) * w2 * (1 - w2))
            s2_phi = phi * sd / (w1 * w2)
            r_phi = tetrachoric(phi, w1, w2)
            add("phi_within_A1", "pair", f"{x} x {y}", phi, phi, phi, "phi", "measured",
                "decision 13: within-A1 cross-vendor phi (post-cutoff, repetition 0)", SCORED.name,
                note=f"n = {n}; error rates {w1:.4f} and {w2:.4f}; implied var(D) {s2_phi:.4f} (Gamma family); "
                     f"implied latent correlation {r_phi:.4f} (probit family)")
            if best is None or s2_phi > best[0]:
                best = (s2_phi, f"{x} x {y}")
            if best_r is None or r_phi > best_r[0]:
                best_r = (r_phi, f"{x} x {y}")
    assert best is not None and best_r is not None
    add("var_D", "global", "shared difficulty", best[0] / 2, 0.0, best[0], "variance (mean 1)", "measured",
        "rule 5 and decision 13 (Spiro as consistency check, ADR 0015 amendment 2): 0 (Stage 5 threads) to the "
        "within-A1 phi, base the midpoint", ["stage5-threads.csv", SCORED.name], ["conservative-high"],
        f"high from the pair {best[1]}; Gamma sensitivity family")
    add("rho_D", "global", "shared difficulty", best_r[0] / 2, 0.0, best_r[0], "latent correlation", "measured",
        "ADR 0015 amendment 2: decision 13 on the latent scale, 0 (Stage 5 threads) to the tetrachoric map of the "
        "within-A1 phi, base the midpoint", ["stage5-threads.csv", SCORED.name], ["conservative-high"],
        f"high from the pair {best_r[1]}; consistency: Spiro's continuous error correlation {spiro} "
        f"({spiro_row['value_id']}) is of the same order")
    e_ref = statistics.fmean(rates.values())
    vb, vl, vh = a(asm, "A34")
    add("rho_S", "global", "model factor", rho_from_cv2(vb, e_ref), rho_from_cv2(vl, e_ref), rho_from_cv2(vh, e_ref),
        "latent loading (share of the non-shared latent variance)", "assumption",
        "ADR 0015 amendment 2: A34 mapped so that the model factor alone gives CV^2 = var_S of the period error rate",
        ["A34"], [], f"at the mean A1 post-cutoff error rate of the three LLM arms, {e_ref:.4f}")

    # --- scenario values
    p, lo, hi = pts(by["chi_window"])
    r = rule3(p, lo, hi, prob=True)
    add("chi_window", "scenario", "classification rules", r["base"], r["low"], r["high"],
        "share invalidated in a three-year window", "sourced", "rule 3 (decision 13)", r["vids"], r["flags"])
    add("rule_volatility", "scenario", "classification rules", r["base"] / 36, r["low"] / 36, r["high"] / 36,
        "share invalidated per month", "sourced", "chi_window / 36 months (docs/model.md section 7)", r["vids"])
    for aid in ("A35", "A36", "A37", "A38", "A39", "A40", "A41"):
        row = asm[aid]
        b, l, h = a(asm, aid)
        add(row["symbol"], "scenario", row["scope"], b, l, h, row["unit"], "assumption", "rule 4", [aid])

    # --- Stage 4 values (assumptions, carried over) and design values
    for x in D["stage4"]:
        sym = "s_pool" if x["symbol"] == "s" else x["symbol"]
        add(sym, "tier" if x["level"] not in ("all",) else "global", x["level"], float(x["base"]), float(x["low"]),
            float(x["high"]), x["unit"], "assumption (Stage 4)", "rule 4 (ADR 0016)", "stage4-values.csv")
    for prm, val, note in (("lambda", 1.0, "weight of CVaR, swept (ADR 0015)"), ("alpha", 0.95, "CVaR level"),
                           ("q_scenarios", 1000.0, "scenarios per run"), ("f_a", 0.05, "M2a false escalation"),
                           ("f_b", 0.20, "M2b false escalation")):
        add(prm, "global", "design", val, val, val, "", "design", "ADR 0015", "", note=note)

    # =========================================================== task table
    T = []
    pidx = {(r["param"], r["scope_type"], r["scope"], r["arm"]): r for r in P}

    def get(param, scope_type, scope, arm=""):
        r = pidx[(param, scope_type, scope, arm)]
        return float(r["base"]), float(r["low"]), float(r["high"]), r["provenance"]

    def tadd(tid, param, vals, unit, prov, frm, arm="", flags=""):
        T.append(dict(task_id=tid, param=param, arm=arm, base=fmt(vals[0]), low=fmt(vals[1]), high=fmt(vals[2]),
                      unit=unit, provenance=prov, derived_from=frm, flags=flags))

    task_variant = {}
    for (arch, var), tasks in D["variant_tasks"].items():
        if arch in ("A2",) or (arch == "A1" and var != "post_cutoff"):
            continue
        for t in tasks:
            task_variant[t] = (arch, var)
    hr = get("hR_ratio", "global", "decision types other than A4")
    mu = get("mu_frac", "global", "all M4 tasks")
    arms_all = sorted({k[0] for k in ai})
    for t in D["catalogue"]:
        tid, dt = t["task_id"], t["decision_type"]
        for prm, tier_col in (("V_i", "V_tier"), ("L_i", "L_tier"), ("phi_i", "phi_tier")):
            b, l, h, pv = get(prm, "tier", t[tier_col])
            tadd(tid, prm, (b, l, h), "", pv, f"{prm} tier {t[tier_col]}")
        eh = get("eH", "decision_type", dt)
        tadd(tid, "q (= eH)", eh[:3], "errors per case", eh[3], f"eH {dt}")
        if ("h0", "task", tid, "") in pidx:
            h0 = get("h0", "task", tid)
            src0 = f"h0 task {tid}"
        else:
            h0 = get("h0", "decision_type", dt)
            src0 = f"h0 {dt}"
        tadd(tid, "h0", h0[:3], "hours per case", h0[3], src0)
        if dt in A4_TYPES:
            hrv = get("hR", "decision_type", dt)
            tadd(tid, "hR", hrv[:3], "hours per case", hrv[3], f"hR {dt}")
        else:
            tadd(tid, "hR", (hr[0] * h0[0], hr[1] * h0[1], hr[2] * h0[2]), "hours per case", "sourced+assumption",
                 "hR_ratio x h0")
        tadd(tid, "mu", (mu[0] * h0[0], mu[1] * h0[1], mu[2] * h0[2]), "hours per case", "assumption", "mu_frac x h0")
        tadd(tid, "feasible_modes", ("", "", ""), "", "assumption (Stage 4)", "task-catalogue.csv",
             flags=t["feasible_modes"])
        # AI per arm
        if tid in task_variant:
            arch, var = task_variant[tid]
            for arm in arms_all:
                if (arm, arch, var) not in ai:
                    continue
                v = ai[(arm, arch, var)]
                tadd(tid, "eAI", v["eAI"], "errors per case", "measured", f"{arch} {var}", arm)
                tadd(tid, "A", v["A"], "AUROC", "measured", f"{arch} {var}", arm)
                tadd(tid, "cAI", v["cAI"], "EUR per case", "measured", f"{arch} {var}", arm)
                src_arch = M4_BORROW[arch]
                if (arm, src_arch) in m4:
                    fl = "" if src_arch == arch else f"borrowed-{src_arch}"
                    for prm in ("pi", "eA", "kappa"):
                        tadd(tid, prm, m4[(arm, src_arch)][prm], "", "measured", f"{src_arch} agent", arm, fl)
        elif tid in ANCHORED:
            arch, var, kind = ANCHORED[tid]
            for arm in LLM_ARMS:
                v = ai[(arm, arch, var)]
                if kind == "judgement":
                    e = v["eAI"][0]
                    ev = (e, e / 2, min(1.0, 2 * e))
                else:
                    up = wilson(v["k"], v["n"])[1]
                    ev = (up, v["eAI"][0], min(1.0, 4 * up))
                tadd(tid, "eAI", ev, "errors per case", "assumption", f"anchor {arch} {var} (decision 13)", arm,
                     "anchored")
                tadd(tid, "A", v["A"], "AUROC", "measured", f"anchor {arch} {var}", arm, "anchored")
                tadd(tid, "cAI", v["cAI"], "EUR per case", "measured", f"anchor {arch} {var}", arm, "anchored")
                for prm in ("pi", "eA", "kappa"):
                    tadd(tid, prm, m4[(arm, "A5")][prm], "", "measured", "A5 agent", arm, "borrowed-A5")
        # regime change per arm
        for case, tasks in case_tasks.items():
            if tid in tasks:
                for (arm, c, cond), e in sorted(stale.items()):
                    if c == case:
                        tadd(tid, f"eAI_regime_{cond}", (e, e, e), "errors per case", "measured", f"A2 {case}", arm)

    # =========================================================== sweeps
    S = []
    k = 0
    for r in P:
        if r["provenance"] == "design" or not r["low"] or r["low"] == r["high"]:
            continue
        k += 1
        S.append(dict(sweep_id=f"OAT-{k:03d}", kind="one-at-a-time", param_1=r["param"], scope_1=r["scope"],
                      arm_1=r["arm"], levels_1=f"{r['low']};{r['base']};{r['high']}", param_2="", scope_2="",
                      levels_2="", note="rule 10" + FAMILY_NOTE.get(r["param"], "")))

    def levels(prm, st, sc):
        b, l, h, _ = get(prm, st, sc)
        return ";".join(fmt(x) for x in sorted({l, (l + b) / 2, b, (b + h) / 2, h}))

    grids = [("beta0", "global", "reviewer", "s", "global", "reviewer", "H2: deference and its rise with load"),
             ("beta0", "global", "reviewer", "rho_D", "global", "shared difficulty", "H3/P-iii with review (probit family; var_D for the Gamma sensitivity, ADR 0015 amendment 2)"),
             ("m", "global", "reviewer", "beta0", "global", "reviewer", "reviewer form"),
             ("P_scale", "", "", "beta0", "global", "reviewer", "H1/P-iv: propagation under review"),
             ("chi_event", "scenario", "classification rules", "tau_AI", "scenario", "all AI tasks", "H4/P-v")]
    for i, (p1, s1, c1, p2, s2, c2, note) in enumerate(grids, 1):
        lv1 = "0.5;0.75;1;1.375;1.75" if p1 == "P_scale" else levels(p1, s1, c1)
        S.append(dict(sweep_id=f"GRID-{i}", kind="two-way grid", param_1=p1, scope_1=c1, arm_1="", levels_1=lv1,
                      param_2=p2, scope_2=c2, levels_2=levels(p2, s2, c2),
                      note=note + ("; P_scale multiplies all P intensities, from the medium tier's range "
                                   "(0.10/0.20 to 0.35/0.20)" if p1 == "P_scale" else "")))
    r0 = pidx[("r0_robustness", "scenario", "pre-specified reviewer", "")]
    o = pidx[("o_robustness", "scenario", "pre-specified reviewer", "")]
    S.append(dict(sweep_id="SCEN-ROBUST", kind="scenario", param_1="r0", scope_1="global", arm_1="",
                  levels_1=r0["base"], param_2="o", scope_2="global", levels_2=o["base"],
                  note="pre-specified reviewer (ADR 0019 decision 12): global r(rho) = r0 delta(rho) / delta(0), global o (corrected 2026-11-19, ADR 0020)"))
    return P, T, S


def render(rows, fields) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    D = load()
    P, T, S = build(D)
    outs = {OUT_PARAMS: render(P, PARAM_FIELDS), OUT_TASKS: render(T, TASK_FIELDS), OUT_SWEEPS: render(S, SWEEP_FIELDS)}
    if args.check:
        # line endings are ignored, so a checkout with CRLF conversion does not count as a difference
        bad = [p for p, txt in outs.items()
               if not p.exists() or p.read_text(encoding="utf-8").replace("\r\n", "\n") != txt]
        for p in bad:
            print("DIFFERS:", p)
        print("check:", "OK" if not bad else f"{len(bad)} file(s) differ")
        return 1 if bad else 0
    for p, txt in outs.items():
        p.write_text(txt, encoding="utf-8", newline="")
    print(f"{len(P)} parameter rows, {len(T)} task rows, {len(S)} sweeps; USD per EUR {D['usd_per_eur']:.4f} "
          f"({D['n_rates']} ECB rates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
