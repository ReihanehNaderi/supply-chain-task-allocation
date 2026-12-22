"""Stage 5 analysis, written before the data (ADR 0018 decision 8).

Reads the scored rows (`*-scored.jsonl`) and agent episodes (`*-agents.jsonl`) of the given runs and
writes the measured parameters to data/calibrated_params/ and a summary to results/stage5-summary.md:

  stage5-error-rates.csv  per arm x archetype x variant: n, errors (failures count as errors), failure
                          classes, error rate with a Wilson 95 % interval, AUROC of the confidence for
                          correctness with a bootstrap interval ("NR" if fewer than 10 errors or 10
                          correct answers), mean tokens and cost per call;
  stage5-a1-strata.csv    A1 by language and by stratum (post-cutoff vs contamination);
  stage5-cross-arm.csv    pairwise error association between arms on shared instances (phi, Yule's Q);
  stage5-threads.csv      per arm: errors per thread vs independence; mean pairwise correlation of
                          step errors with a bootstrap interval (the shared-factor estimate, model.md §6);
  stage5-staleness.csv    A2: share new-rule, stale and other answers per condition;
  stage5-consistency.csv  repeated instances: share whose correctness is identical in all runs;
  stage5-m4.csv           agent episodes: completion pi, error among completed e^A, cost ratio kappa.

Only repetition 0 enters the rates; repetitions enter the consistency table only.

Usage (from the project root):
    python scripts/stage5_analysis.py results/experiment_logs/<run>-scored.jsonl [...] \
        [--agents results/experiment_logs/<run>-agents.jsonl ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PARAMS = REPO / "data" / "calibrated_params"
INSTANCES = REPO / "data" / "instances"
SUMMARY = REPO / "results" / "stage5-summary.md"
MIN_CLASS = 10
BOOT = 1000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def auroc(conf: list[float], correct: list[bool]) -> float:
    """P(confidence of a correct answer > that of a wrong one); ties count half (Mann-Whitney)."""
    pos = [c for c, y in zip(conf, correct) if y]
    neg = [c for c, y in zip(conf, correct) if not y]
    if not pos or not neg:
        return float("nan")
    ranked = sorted([(c, 1) for c in pos] + [(c, 0) for c in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2
        rank_sum += mid * sum(1 for k in range(i, j) if ranked[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bootstrap(values: list, stat, seed: str, b: int = BOOT) -> tuple[float, float]:
    rng = random.Random(seed)
    out = []
    for _ in range(b):
        sample = [values[rng.randrange(len(values))] for _ in values]
        v = stat(sample)
        if not math.isnan(v):
            out.append(v)
    if len(out) < b // 2:
        return float("nan"), float("nan")
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def phi_and_q(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """a = both wrong, b = first only, c = second only, d = both right."""
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = (a * d - b * c) / den if den else float("nan")
    a2, b2, c2, d2 = a + .5, b + .5, c + .5, d + .5
    q = (a2 * d2 - b2 * c2) / (a2 * d2 + b2 * c2)
    return phi, q


def read(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def merge(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """One row per (arm, instance, repetition) across runs, in the order the files were given.

    A model outcome (ok or a model failure) wins over an infrastructure failure, and a later model
    outcome replaces an earlier one only if the earlier was infrastructure (the cache makes repeated
    calls identical anyway). Calls that only ever failed on the infrastructure side are returned
    separately as missing: they are reported, never counted as model errors (ADR 0018, decision 8)."""
    best: dict[tuple, dict] = {}
    for r in rows:
        key = (r["arm"], r["instance_id"], r["repetition"])
        old = best.get(key)
        if old is None or (old.get("infrastructure") and not r.get("infrastructure")):
            best[key] = r
    kept = [r for r in best.values() if not r.get("infrastructure")]
    missing = [r for r in best.values() if r.get("infrastructure")]
    return kept, missing


def error_rates(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["repetition"] == 0 and r["archetype"] != "A2":
            groups[(r["arm"], r["archetype"], r["variant"])].append(r)
    out = []
    for (arm, arch, var), g in sorted(groups.items()):
        n, errors = len(g), sum(not r["correct"] for r in g)
        p, lo, hi = wilson(errors, n)
        ok = [r for r in g if not r["failed"] and r.get("confidence") is not None]
        n_right, n_wrong = sum(r["correct"] for r in ok), sum(not r["correct"] for r in ok)
        if n_right >= MIN_CLASS and n_wrong >= MIN_CLASS:
            pairs = [(r["confidence"], r["correct"]) for r in ok]
            a = auroc([c for c, _ in pairs], [y for _, y in pairs])
            a_lo, a_hi = bootstrap(pairs, lambda s: auroc([c for c, _ in s], [y for _, y in s]), f"auroc:{arm}:{var}")
            auc = (f"{a:.3f}", f"{a_lo:.3f}", f"{a_hi:.3f}")
        else:
            auc = ("NR", "NR", "NR")
        failures = defaultdict(int)
        for r in g:
            if r["failed"]:
                failures[r["status"]] += 1
        out.append({"arm": arm, "archetype": arch, "variant": var, "n": n, "errors": errors,
                    "error_rate": f"{p:.4f}", "ci_low": f"{lo:.4f}", "ci_high": f"{hi:.4f}",
                    "failures": sum(failures.values()), "failure_classes": json.dumps(dict(failures)),
                    "auroc": auc[0], "auroc_low": auc[1], "auroc_high": auc[2],
                    "mean_confidence": f"{sum(r['confidence'] for r in ok) / len(ok):.3f}" if ok else "NR",
                    "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in g) / n),
                    "mean_completion_tokens": round(sum(r["completion_tokens"] for r in g) / n),
                    "mean_cost_usd": f"{sum(r['cost_usd'] for r in g) / n:.6f}"})
    return out


def a1_languages(path: Path = INSTANCES / "A1.jsonl") -> dict[str, str]:
    """instance_id -> language of the description; the scored rows do not carry it (fixed 2026-11-13)."""
    if not path.exists():
        return {}
    return {r["instance_id"]: r["input"]["language"] for r in read([str(path)])}


def a1_strata(rows: list[dict], languages: dict[str, str] | None = None) -> list[dict]:
    languages = languages if languages is not None else a1_languages()
    groups = defaultdict(list)
    for r in rows:
        if r["repetition"] == 0 and r["archetype"] == "A1":
            groups[(r["arm"], "stratum", r["variant"])].append(r)
            if r["variant"] == "post_cutoff":
                groups[(r["arm"], "language", languages.get(r["instance_id"], "?"))].append(r)
    out = []
    for (arm, kind, key), g in sorted(groups.items()):
        p, lo, hi = wilson(sum(not r["correct"] for r in g), len(g))
        hs6 = sum(not r.get("hs6_correct", False) for r in g)
        out.append({"arm": arm, "by": kind, "group": key, "n": len(g), "cn8_error_rate": f"{p:.4f}",
                    "ci_low": f"{lo:.4f}", "ci_high": f"{hi:.4f}", "hs6_error_rate": f"{hs6 / len(g):.4f}"})
    return out


def cross_arm(rows: list[dict]) -> list[dict]:
    by = defaultdict(dict)
    for r in rows:
        if r["repetition"] == 0 and r["archetype"] != "A2":
            by[r["instance_id"]][r["arm"]] = r["correct"]
    arms = sorted({a for v in by.values() for a in v})
    out = []
    for i, x in enumerate(arms):
        for y in arms[i + 1:]:
            shared = [(v[x], v[y]) for v in by.values() if x in v and y in v]
            if not shared:
                continue
            cells = lambda s: (sum(not a and not b for a, b in s), sum(not a and b for a, b in s),  # noqa: E731
                               sum(a and not b for a, b in s), sum(a and b for a, b in s))
            a, b, c, d = cells(shared)
            row = {"arm_1": x, "arm_2": y, "shared_instances": len(shared), "both_wrong": a,
                   "only_1_wrong": b, "only_2_wrong": c}
            if 0 in (a + b, c + d, a + c, b + d):  # an arm never (or always) wrong: association undefined
                row.update({"phi": "NR", "phi_low": "NR", "phi_high": "NR", "yule_q": "NR"})
            else:
                phi, q = phi_and_q(a, b, c, d)
                lo, hi = bootstrap(shared, lambda s: phi_and_q(*cells(s))[0], f"phi:{x}:{y}")
                row.update({"phi": f"{phi:.4f}", "phi_low": f"{lo:.4f}", "phi_high": f"{hi:.4f}",
                            "yule_q": f"{q:.4f}"})
            out.append(row)
    return out


def mean_pairwise_corr(threads: list[list[bool]]) -> float:
    """(Var(X) - sum p_s q_s) / sum_{s != t} sqrt(p_s q_s p_t q_t), X = errors per thread."""
    k = len(threads[0])
    p = [sum(t[s] for t in threads) / len(threads) for s in range(k)]
    x = [sum(t) for t in threads]
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / (len(x) - 1)
    ind = sum(ps * (1 - ps) for ps in p)
    den = sum(math.sqrt(p[s] * (1 - p[s]) * p[t] * (1 - p[t])) for s in range(k) for t in range(k) if s != t)
    return (var - ind) / den if den else float("nan")


def thread_dependence(rows: list[dict]) -> list[dict]:
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["repetition"] == 0 and r.get("thread_id"):
            by[r["arm"]][r["thread_id"]][r["step"]] = not r["correct"]
    out = []
    for arm, ths in sorted(by.items()):
        complete = [[t[s] for s in range(1, 8)] for t in ths.values() if len(t) == 7]
        if len(complete) < 30:
            continue
        rho = mean_pairwise_corr(complete)
        lo, hi = bootstrap(complete, mean_pairwise_corr, f"threads:{arm}")
        dist = defaultdict(int)
        for t in complete:
            dist[sum(t)] += 1
        p = [sum(t[s] for t in complete) / len(complete) for s in range(7)]
        out.append({"arm": arm, "threads": len(complete), "mean_errors_per_thread": f"{sum(map(sum, complete)) / len(complete):.4f}",
                    "variance_observed": f"{_var([sum(t) for t in complete]):.4f}",
                    "variance_if_independent": f"{sum(x * (1 - x) for x in p):.4f}",
                    "mean_pairwise_correlation": f"{rho:.4f}", "ci_low": f"{lo:.4f}", "ci_high": f"{hi:.4f}",
                    "errors_per_thread_distribution": json.dumps(dict(sorted(dist.items())))})
    return out


def _var(x: list[float]) -> float:
    m = sum(x) / len(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1)


def staleness(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["repetition"] == 0 and r["archetype"] == "A2":
            base = r["variant"].rsplit("-", 1)[0]
            groups[(r["arm"], base, r.get("condition") or r["meta"].get("condition"))].append(r)
    out = []
    for (arm, base, cond), g in sorted(groups.items()):
        n = len(g)
        new = sum(r["correct"] for r in g)
        stale = sum(bool(r.get("stale")) for r in g)
        out.append({"arm": arm, "case": base, "condition": cond, "n": n, "new_rule_share": f"{new / n:.4f}",
                    "stale_share": f"{stale / n:.4f}", "other_share": f"{(n - new - stale) / n:.4f}",
                    "failures": sum(r["failed"] for r in g),
                    "note": "stale baseline (new rule not in context)" if cond == "none" else ""})
    return out


def consistency(rows: list[dict]) -> list[dict]:
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["arm"]][r["instance_id"]][r["repetition"]] = r["correct"]
    out = []
    for arm, inst in sorted(by.items()):
        full = [v for v in inst.values() if {0, 1, 2} <= set(v)]
        if not full:
            continue
        same = sum(len({v[0], v[1], v[2]}) == 1 for v in full)
        p, lo, hi = wilson(same, len(full))
        out.append({"arm": arm, "instances_repeated": len(full), "identical_correctness_share": f"{p:.4f}",
                    "ci_low": f"{lo:.4f}", "ci_high": f"{hi:.4f}",
                    "error_rate_rep0": f"{sum(not v[0] for v in full) / len(full):.4f}"})
    return out


def m4(episodes: list[dict], rows: list[dict]) -> list[dict]:
    m2_cost = {(r["arm"], r["instance_id"]): r["cost_usd"] for r in rows if r["repetition"] == 0}
    groups = defaultdict(list)
    for e in episodes:
        groups[(e["arm"], e["instance_id"].split("-")[0])].append(e)
    out = []
    for (arm, arch), g in sorted(groups.items()):
        done = [e for e in g if e["status"] == "completed"]
        pi, pi_lo, pi_hi = wilson(len(done), len(g))
        wrong = sum(not e.get("score", {}).get("correct", False) for e in done)
        ea, ea_lo, ea_hi = wilson(wrong, len(done)) if done else (float("nan"),) * 3
        pairs = [(e["cost_usd"], m2_cost[(arm, e["instance_id"])]) for e in g
                 if (arm, e["instance_id"]) in m2_cost and m2_cost[(arm, e["instance_id"])] > 0]
        kappa = (sum(a for a, _ in pairs) / sum(b for _, b in pairs)) if pairs else float("nan")
        out.append({"arm": arm, "archetype": arch, "episodes": len(g), "completed": len(done),
                    "pi": f"{pi:.4f}", "pi_low": f"{pi_lo:.4f}", "pi_high": f"{pi_hi:.4f}",
                    "e_A": f"{ea:.4f}", "e_A_low": f"{ea_lo:.4f}", "e_A_high": f"{ea_hi:.4f}",
                    "kappa_cost_ratio": f"{kappa:.3f}", "mean_turns": f"{sum(e['turns'] for e in g) / len(g):.2f}"})
    return out


def write_csv(name: str, rows: list[dict], out_dir: Path) -> None:
    if not rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / name).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse(rows: list[dict], episodes: list[dict]) -> dict[str, list[dict]]:
    return {"stage5-error-rates.csv": error_rates(rows), "stage5-a1-strata.csv": a1_strata(rows),
            "stage5-cross-arm.csv": cross_arm(rows), "stage5-threads.csv": thread_dependence(rows),
            "stage5-staleness.csv": staleness(rows), "stage5-consistency.csv": consistency(rows),
            "stage5-m4.csv": m4(episodes, rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scored", nargs="+")
    ap.add_argument("--agents", nargs="*", default=[])
    ap.add_argument("--out", default=str(PARAMS))
    ap.add_argument("--summary", default=str(SUMMARY), help="summary file (a pilot keeps its own, e.g. "
                                                          "results/stage5-pilot/stage5-summary.md)")
    a = ap.parse_args()
    rows, missing = merge(read(a.scored))
    episodes = read(a.agents)
    tables = analyse(rows, episodes)
    by_arm = defaultdict(int)
    for r in missing:
        by_arm[r["arm"]] += 1
    lines = ["# Stage 5 results summary", "", f"Generated by `scripts/stage5_analysis.py` from {len(rows):,} scored "
             f"calls and {len(episodes):,} agent episodes.",
             f"Calls that only failed on the infrastructure side (missing, not counted as errors): {len(missing)} "
             f"{dict(by_arm)}.", ""]
    for name, t in tables.items():
        write_csv(name, t, Path(a.out))
        lines += [f"## {name}", "", f"{len(t)} rows", ""]
        if t:
            lines += ["| " + " | ".join(t[0]) + " |", "|" + "---|" * len(t[0])]
            lines += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in t[:60]] + [""]
    summary = Path(a.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text("\n".join(lines), encoding="utf-8")
    print(f"tables -> {a.out}; summary -> {summary}")


if __name__ == "__main__":
    main()
