"""Descriptive robustness checks of the results (Stage 11).

Every check reads existing outputs of Stages 6 and 9 and changes none of them. None is a test: no Holm family, no
verdict. Each writes one table to results/stage11-review/ and the folder's manifest (table, rows, bytes, SHA-256),
so that the article's numbers are read through sha-pinned entries of results/article-numbers-spec.yml.

    jdecomp    J_sim = mean C0 + mean Lambda + lambda CVaR(Lambda) for every Layer A plan, beside the programme's
               fixed, expected-loss and CVaR terms.
    approval   the error of approval (M3) against min(e^AI, e^H) and the per-task expected cost of every mode,
               per arm and reviewer.
    h3k        the H3 gap S(P8) - S(P8-c) over the Layer C points, by the dispersion lever k.
    plans      the modes of P6 and P8 in sensitivity cases 7 and 11c (and Layer A, baseline), task by task.
    dilution   whether the realised review quality ever falls below its unloaded value, by layer and policy.
    robust     per family of runs, the range of G and the classes of P8 against P6; P8 against P2 and P5-r in the
               regime-change grid; the P8 plans with any approval.

Raw replication files (results/stage9/raw/, git-ignored) are read by the paths and SHA-256 of the cells tables.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from allocation import M0, M1, M2A, M2B, M3, M4  # noqa: E402
from allocation.core import cvar, delta, mode_errors  # noqa: E402

STAGE9 = ROOT / "results" / "stage9"
OUT = ROOT / "results" / "stage11-review"
LAM, ALPHA = 1.0, 0.95
ARMS = ("opus", "gemini", "luna")
MODE_NAMES = {M0: "M0", M1: "M1", M2A: "M2a", M2B: "M2b", M3: "M3", M4: "M4"}


# ---- shared ---------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_table(name: str, rows: list[dict], fields: list[str], out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    _manifest(out)
    return path


def _manifest(out: Path) -> None:
    rows = []
    for p in sorted(out.glob("*.csv")):
        if p.name == "manifest.csv":
            continue
        with open(p, encoding="utf-8") as f:
            n = sum(1 for _ in f) - 1
        rows.append(dict(table=p.stem, rows=n, bytes=p.stat().st_size, sha256=sha256(p)))
    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["table", "rows", "bytes", "sha256"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_raw(cell: dict):
    path = STAGE9 / cell["file"]
    if sha256(path) != cell["sha256"]:
        raise SystemExit(f"hash mismatch: {path}")
    return np.load(path, allow_pickle=False)


# ---- jdecomp ----------------------------------------------------------------------------------------------
def decompose(C, Lam, lam: float = LAM, alpha: float = ALPHA) -> dict:
    """The terms of J_sim from (R, months) arrays of C_n and Lambda_n, pooled over replications."""
    C, Lam = np.asarray(C, float).ravel(), np.asarray(Lam, float).ravel()
    tail = cvar(Lam, alpha)
    return dict(months=int(C.size), mean_C0=float((C - Lam).mean()), mean_Lambda=float(Lam.mean()),
                cvar_Lambda=float(tail), J_sim=float(C.mean() + lam * tail))


JDECOMP_FIELDS = ["arm", "scenario", "policy", "basis", "R", "months", "mean_C0", "mean_Lambda", "cvar_Lambda",
                  "J_sim", "J_milp_fixed", "J_milp_expected", "J_milp_cvar", "J_milp", "chain_cost",
                  "error_part_sim", "error_part_milp", "rel_gap"]


def jdecomp(scenarios=("baseline", "regime")) -> list[dict]:
    milp = {(r["arm"], r["scenario"], r["policy"], r["basis"]): r
            for r in read_csv(STAGE9 / "analysis-extra" / "extra_milp.csv")
            if r["layer"] == "A" and r["label"].endswith(":base")}
    rows = []
    for c in read_csv(STAGE9 / "cells-A.csv"):
        if not (c["label"].endswith(":base") and c["scenario"] in scenarios):
            continue
        z = load_raw(c)
        valid = z["valid"]
        for basis in ("base", "L"):
            d = decompose(z[f"C_{basis}"][valid], z[f"Lam_{basis}"][valid])
            row = dict(arm=c["arm"], scenario=c["scenario"], policy=c["policy"], basis=basis, R=int(valid.sum()), **d)
            row["error_part_sim"] = d["mean_Lambda"] + LAM * d["cvar_Lambda"]
            m = milp.get((c["arm"], c["scenario"], c["policy"], basis))
            if m:
                if abs(float(m["J_sim"]) - d["J_sim"]) > 1e-6 * abs(d["J_sim"]):
                    raise SystemExit(f"J_sim differs from extra_milp: {row}")
                row.update(J_milp_fixed=float(m["J_milp_fixed"]), J_milp_expected=float(m["J_milp_expected"]),
                           J_milp_cvar=float(m["J_milp_cvar"]), J_milp=float(m["J_milp"]))
                row["chain_cost"] = d["mean_C0"] - row["J_milp_fixed"]
                row["error_part_milp"] = row["J_milp_expected"] + row["J_milp_cvar"]
                row["rel_gap"] = (row["J_milp"] - d["J_sim"]) / d["J_sim"]
            rows.append(row)
    return rows


JGAP_FIELDS = ["arm", "scenario", "basis", "J_P6", "J_P8", "G_eur", "G_pct", "chain_P6", "G_ctrl_pct",
               "err_share_P8", "err_ratio_P8"]


def jgap(rows: list[dict] | None = None) -> list[dict]:
    """G in euros per month and relative to the part of J(P6) that a plan can change (J(P6) minus the error-free
    chain cost the programme leaves out), with the share of P8's J that is error loss and tail, and the ratio of
    that part in the simulation to the programme's. From the table of `jdecomp`."""
    rows = rows if rows is not None else read_csv(OUT / "review-jdecomp.csv")
    by = {(r["arm"], r["scenario"], r["basis"], r["policy"]): r for r in rows}
    out = []
    for (arm, scen, basis, pol), r8 in sorted(by.items()):
        if pol != "P8" or (arm, scen, basis, "P6") not in by:
            continue
        r6 = by[(arm, scen, basis, "P6")]
        J6, J8 = float(r6["J_sim"]), float(r8["J_sim"])
        chain6 = float(r6["chain_cost"])
        err8 = float(r8["mean_Lambda"]) + LAM * float(r8["cvar_Lambda"])
        out.append(dict(arm=arm, scenario=scen, basis=basis, J_P6=J6, J_P8=J8, G_eur=J6 - J8, G_pct=100 * (J6 - J8) / J6,
                        chain_P6=chain6, G_ctrl_pct=100 * (J6 - J8) / (J6 - chain6), err_share_P8=100 * err8 / J8,
                        err_ratio_P8=err8 / float(r8["error_part_milp"])))
    return out


# ---- approval ---------------------------------------------------------------------------------------------
def approval_error(e_ai, e_h, d, m):
    """The error of M3 under the derived reviewer (the model of article Section 3 and online supplement S1): r = (1 - min(1, m q)) d, o = q d, q = e^H."""
    e_ai, e_h = np.asarray(e_ai, float), np.asarray(e_h, float)
    r = (1.0 - np.minimum(1.0, m * e_h)) * d
    o = e_h * d
    return e_ai * (1.0 - r) + (1.0 - e_ai) * o


APPROVAL_FIELDS = ["arm", "reviewer", "task", "feasible_M3", "eAI", "eH", "delta", "e_M3", "min_eAI_eH",
                   "M3_below_min", "hR_over_h0", "best_mode", "best_cost", "cost_M3", "M3_excess_over_best",
                   "cost_M0", "cost_M2a", "cost_M4"]


def approval() -> list[dict]:
    """Per task: the error of M3 against the better of AI alone and a person, and the expected cost
    K_im + V_i L~_i e_im of each feasible mode at the nominal (unloaded) review quality."""
    from allocation.data import build_instance
    rows = []
    for arm in ARMS:
        for reviewer in ("derived", "global"):
            inst = build_instance(arm, reviewer=reviewer)
            d = float(delta(0.0, inst.rv))
            t_a, s_a, t_b, s_b = inst.roc
            E = mode_errors(inst.eH, inst.eR, inst.eAI, inst.eA, t_a, s_a, t_b, s_b, inst.phi, inst.pi,
                            inst.eH, d, inst.rv)
            cost = inst.K + (inst.V * inst.Lt)[:, None] * E
            cost = np.where(inst.feasible, cost, np.inf)
            for i, tid in enumerate(inst.task_ids):
                best = int(np.argmin(cost[i]))
                lo = min(float(inst.eAI[i]), float(inst.eH[i]))
                rows.append(dict(
                    arm=arm, reviewer=reviewer, task=tid, feasible_M3=bool(inst.feasible[i, M3]),
                    eAI=float(inst.eAI[i]), eH=float(inst.eH[i]), delta=d, e_M3=float(E[i, M3]), min_eAI_eH=lo,
                    M3_below_min=bool(E[i, M3] < lo - 1e-12), hR_over_h0=float(inst.hR[i] / inst.h0[i]),
                    best_mode=MODE_NAMES[best], best_cost=float(cost[i, best]),
                    cost_M3=float(cost[i, M3]) if np.isfinite(cost[i, M3]) else "",
                    M3_excess_over_best=(float(cost[i, M3] - cost[i, best]) if np.isfinite(cost[i, M3]) else ""),
                    cost_M0=float(cost[i, M0]) if np.isfinite(cost[i, M0]) else "",
                    cost_M2a=float(cost[i, M2A]) if np.isfinite(cost[i, M2A]) else "",
                    cost_M4=float(cost[i, M4]) if np.isfinite(cost[i, M4]) else ""))
    return rows


# ---- h3k ----------------------------------------------------------------------------------------------------
H3K_FIELDS = ["layer", "arm", "k_bin", "points", "mean_gap", "share_negative", "share_plans_differ", "mean_rho"]
K_BINS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.95), (0.95, 1.0000001))


def h3k() -> list[dict]:
    pts = read_csv(STAGE9 / "analysis" / "points.csv")
    rows = []
    for layer in sorted({p["layer"] for p in pts}):
        for arm in ARMS:
            sel = [p for p in pts if p["layer"] == layer and p["arm"] == arm]
            for lo, hi in K_BINS:
                b = [p for p in sel if lo <= float(p["k"]) < hi]
                if not b:
                    continue
                gap = np.array([float(p["S8"]) - float(p["S8c"]) for p in b])
                rows.append(dict(layer=layer, arm=arm, k_bin=f"[{lo:.2f}, {min(hi, 1.0):.2f}{']' if hi > 1 else ')'}",
                                 points=len(b), mean_gap=float(gap.mean()), share_negative=float((gap < -1e-12).mean()),
                                 share_plans_differ=float(np.mean([p["modes_differ_8_8c"] == "True" for p in b])),
                                 mean_rho=float(np.mean([float(p["rho"]) for p in b]))))
    return rows


# ---- plans ----------------------------------------------------------------------------------------------------
PLANS_FIELDS = ["case", "arm", "scenario", "task", "mode_P6", "mode_P8"]
CASES = ("07-human-D", "11c-company-nu0.03")


def _plan_file(instance_hash: str) -> list[Path]:
    return [Path(p) for p in glob.glob(str(STAGE9 / "raw" / "plans" / f"{instance_hash[:24]}-*.json"))]


def _modes(cell: dict, policy: str) -> list[int]:
    for path in _plan_file(cell["plan_instance"]):
        d = json.loads(path.read_text(encoding="utf-8"))
        rec = d.get(policy)
        if rec and rec.get("plan_hash") == cell["plan_hash"]:
            return rec["modes"]
    raise SystemExit(f"no plan {cell['plan_hash']} for {cell['label']} {policy}")


def plans() -> list[dict]:
    from allocation.data import build_instance
    ids = {arm: build_instance(arm).task_ids for arm in ARMS}
    sens = read_csv(STAGE9 / "cells-sensitivity.csv")
    base = [c for c in read_csv(STAGE9 / "cells-A.csv") if c["label"].endswith(":base") and c["scenario"] == "baseline"]
    groups = [("Layer A", base, "baseline")] + [(case, [c for c in sens if c["label"].startswith(case + ":")], None)
                                                  for case in CASES]
    rows = []
    for case, cells, scen in groups:
        for arm in ARMS:
            by = {}
            for c in cells:
                if c["arm"] == arm and c["policy"] in ("P6", "P8") and (scen is None or c["scenario"] == scen):
                    by.setdefault(c["policy"], c)
            if len(by) < 2:
                continue
            m6, m8 = _modes(by["P6"], "P6"), _modes(by["P8"], "P8")
            for tid, a, b in zip(ids[arm], m6, m8):
                if a != b:
                    rows.append(dict(case=case, arm=arm, scenario=by["P8"]["scenario"], task=tid,
                                     mode_P6=MODE_NAMES[a], mode_P8=MODE_NAMES[b]))
    return rows


# ---- dilution -------------------------------------------------------------------------------------------------
DILUTION_FIELDS = ["layer", "policy_group", "cells", "cells_binding", "share_binding", "min_delta_drop",
                   "min_delta"]


def binding(deltas: np.ndarray, reference: float, tol: float = 1e-9) -> tuple[bool, float]:
    """Whether review quality fell below its reference (unloaded) value in any replication, and by how much."""
    d = np.asarray(deltas, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return False, 0.0
    drop = float(reference - d.min())
    return drop > tol, max(0.0, drop)


def dilution() -> list[dict]:
    """Within each group of cells that share layer, label and scenario, the reference is the highest realised
    review quality of any policy (its unloaded value 1 - beta0 when some policy stays below rho0); a cell binds
    when its lowest realised quality, normal or episode months, lies below that reference.

    Layer B is left out: there beta0 itself is drawn per replication, so the quality differs across replications
    without any load. The added runs are split by run (Jev, the M4 exclusion lifted, the single firm), because
    the single firm has a pool of its own."""
    files = sorted(glob.glob(str(STAGE9 / "cells-*.csv")))
    stats = defaultdict(lambda: [0, 0, 0.0, np.inf])
    for f in files:
        name = Path(f).stem.replace("cells-", "")
        if name.startswith("pilot") or name in ("modemap", "pvmap", "stability", "B"):
            continue
        cells = [c for c in read_csv(Path(f)) if c.get("file")]
        groups = defaultdict(list)
        for c in cells:
            groups[(c["layer"], c["label"], c["scenario"], c["surge"])].append(c)
        for key, cs in groups.items():
            dl = {}
            for c in cs:
                z = load_raw(c)
                dl[c["policy"]] = np.concatenate([z["rq_normal"][:, 0], z["rq_episode"][:, 0]])
            finite = [v[np.isfinite(v)] for v in dl.values()]
            finite = [v for v in finite if v.size]
            if not finite:
                continue
            ref = max(float(v.max()) for v in finite)
            for c in cs:
                grp = "P6-P8 family" if c["policy"] in ("P6", "P6-n", "P7", "P7-d", "P7-p", "P8", "P8-c") else "rules"
                b, drop = binding(dl[c["policy"]], ref)
                layer = f"added:{c['label'].split(':')[0]}" if name == "added" else name
                s = stats[(layer, grp)]
                s[0] += 1
                s[1] += int(b)
                s[2] = max(s[2], drop)
                fin = dl[c["policy"]][np.isfinite(dl[c["policy"]])]
                if fin.size:
                    s[3] = min(s[3], float(fin.min()))
    return [dict(layer=k[0], policy_group=k[1], cells=v[0], cells_binding=v[1], share_binding=v[1] / v[0] if v[0] else 0.0,
                 min_delta_drop=v[2], min_delta=v[3]) for k, v in sorted(stats.items())]


ROBUST_FAMILIES = (("Layer A", ("A",), "analysis/paired"), ("Layer A reruns", ("robust-v1-A", "robust-gamma-A"),
                                                                  "analysis/paired"),
                   ("Layer C", ("C", "robust-v1-C", "robust-gamma-C"), "analysis/paired"),
                   ("phase grids", ("grids",), "analysis/paired"),
                   ("one-at-a-time sweeps", ("oat",), "analysis-extra-oat/extra_oat_paired"),
                   ("sensitivity cases", ("sensitivity",), "analysis/paired"),
                   ("added runs", ("added",), "analysis/paired"), ("Layer B", ("B",), "analysis/paired"))
ROBUST_FIELDS = ["family", "layers", "measure", "rows", "minimum", "maximum", "better", "equivalent", "inconclusive",
                 "worse", "with_approval"]


def robust() -> list[dict]:
    """Which conclusions hold over every family of runs. Per family: the
    range of G and the classes of P8 against P6; in the regime-change grid, P8 against P2 and P5-r; and the plans
    with any approval, from the Layer C points and the mode map. Descriptive: every 'always' or 'never' of the
    robustness statement is one of these counts."""
    out = []
    for family, layers, table in ROBUST_FAMILIES:
        rows = [r for r in read_csv(STAGE9 / f"{table}.csv") if r["layer"] in layers]
        g = [float(r["estimate"]) for r in rows if r["comparison"] == "G" and r["estimate"] not in ("", "nan")]
        out.append(dict(family=family, layers=";".join(layers), measure="G", rows=len(g),
                        minimum=min(g) if g else "", maximum=max(g) if g else ""))
        cls = [r["cls"] for r in rows if r["comparison"] == "P8-vs-P6"]
        out.append(dict(family=family, layers=";".join(layers), measure="P8 against P6", rows=len(cls),
                        **{k: cls.count(k) for k in ("better", "equivalent", "inconclusive", "worse")}))
    g_all = [r for r in out if r["measure"] == "G"]
    out.append(dict(family="all families", layers="", measure="G", rows=sum(r["rows"] for r in g_all),
                    minimum=min(r["minimum"] for r in g_all), maximum=max(r["maximum"] for r in g_all)))
    c_all = [r for r in out if r["measure"] == "P8 against P6"]
    out.append(dict(family="all families", layers="", measure="P8 against P6", rows=sum(r["rows"] for r in c_all),
                    **{k: sum(r[k] for r in c_all) for k in ("better", "equivalent", "inconclusive", "worse")}))
    torn = [r for r in read_csv(STAGE9 / "analysis" / "tornado.csv") if r["basis"] == "base" and r["base"] == "main"]
    own = {}
    for r in torn:
        own.setdefault(r["row"], set()).add(r["scenario"])
    other = [abs(float(r["dG"])) for r in torn if r["row"] != "OAT-200"
             and r["scenario"] == ("baseline" if "baseline" in own[r["row"]] else sorted(own[r["row"]])[0])]
    out.append(dict(family="one-at-a-time sweeps", layers="oat", measure="largest change of G but the agent's fixed cost",
                    rows=len(other), maximum=max(other)))
    grid = [r for r in read_csv(STAGE9 / "analysis" / "paired.csv")
            if r["layer"] == "grids" and r["label"].startswith("GRID-5") and r["comparison"] in ("P8-vs-P2", "P8-vs-P5-r")]
    cls = [r["cls"] for r in grid]
    out.append(dict(family="regime-change grid", layers="grids", measure="P8 against P2 and P5-r", rows=len(cls),
                    **{k: cls.count(k) for k in ("better", "equivalent", "inconclusive", "worse")}))
    pts = [r for r in read_csv(STAGE9 / "analysis" / "points.csv") if r["infeasible"] != "True"]
    m3 = [int(float(r["nM3_8"])) for r in pts if r["nM3_8"] not in ("", "nan")]
    out.append(dict(family="Layer C", layers="C;robust-v1-C;robust-gamma-C", measure="P8 plans with approval",
                    rows=len(m3), minimum=min(m3), maximum=max(m3), with_approval=sum(1 for x in m3 if x > 0)))
    mm = [r for r in read_csv(STAGE9 / "analysis" / "modemap.csv") if r["policy"] == "P8"]
    plans_ = defaultdict(int)
    for r in mm:
        plans_[(r["arm"], r["s_pool"], r["variant"], r["a"])] += r["mode"] == "M3"
    out.append(dict(family="mode map", layers="modemap", measure="P8 plans with approval", rows=len(plans_),
                    minimum=min(plans_.values()), maximum=max(plans_.values()),
                    with_approval=sum(1 for v in plans_.values() if v > 0)))
    return out


CHECKS = {"jdecomp": (jdecomp, JDECOMP_FIELDS), "jgap": (jgap, JGAP_FIELDS),
          "approval": (approval, APPROVAL_FIELDS), "h3k": (h3k, H3K_FIELDS),
          "plans": (plans, PLANS_FIELDS), "dilution": (dilution, DILUTION_FIELDS),
          "robust": (robust, ROBUST_FIELDS)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checks", nargs="*", default=list(CHECKS), choices=list(CHECKS))
    a = ap.parse_args(argv)
    for name in a.checks:
        fn, fields = CHECKS[name]
        rows = fn()
        path = write_table(f"review-{name}", rows, fields)
        print(f"{name}: {len(rows)} rows -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
