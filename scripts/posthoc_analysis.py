"""The analysis of the two post hoc runs of ADR 0027 (exploratory: no Holm family, no verdict).

It calls the frozen statistics of `src/experiments/analysis.py` unchanged (compare_cell, the resampler, the
BCa intervals, the region of practical equivalence) on the post hoc store, and adds two descriptive tables:
- `modes`: the number of tasks in each mode in every policy's plan (R1, the lifted calibration);
- `vs_layer_b`: R2 minus Layer B, paired replication by replication (the same seeds), for the regret of every
  policy and for P8 against every benchmark.

The two sensitivity runs of ADR 0029 (exploratory, no verdict) have their own entry, `run_sensitivity`:
- run C (`posthoc-C-reviewer`): the frozen compare_cell unchanged (lambda = 1, alpha = 0.95);
- run D (`posthoc-D-tail`): G and P8 against P6 with J = C + lambda CVaR_alpha at each variant's own lambda and
  alpha, through the frozen Resampler.J with those values passed as arguments (the frozen files are not edited);
- both: the modes of every plan per policy and per task, the planned load, and the change against Layer A at
  baseline, paired replication by replication (the same seeds; descriptive).

Usage (from the project root):
    python scripts/posthoc_analysis.py results/stage11-posthoc --out results/stage11-posthoc/analysis
    python scripts/posthoc_analysis.py results/stage11-sensitivity --out results/stage11-sensitivity/analysis \
        --layers posthoc-C-reviewer,posthoc-D-tail
    python scripts/posthoc_analysis.py <dress store> --out <dir> --B 200       # a dress run (not a result)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from allocation import MODES  # noqa: E402
from experiments import design, stats  # noqa: E402
from experiments.analysis import (BASES, Data, _diff, _interval, _J, _ratio, _rel, _resampler,  # noqa: E402
                                  compare_cell, scenarios_of)

R1, R2 = "posthoc-A-lifted", "posthoc-B-holdeA"
RC, RD = "posthoc-C-reviewer", "posthoc-D-tail"
STAGE9 = ROOT / "results" / "stage9"


def regret(rs, groups, p, basis):
    Jo = _J(rs, groups["oracle"], basis)
    return _ratio(_diff(_J(rs, groups[p], basis), Jo), Jo)


def run(root: Path, arms=design.LLM_ARMS, B: int = stats.B_REPORT, stage9: Path = STAGE9) -> dict:
    out = {t: [] for t in ("groups", "paired", "criteria", "layer_b", "modes", "vs_layer_b")}
    d = Data(root, arms, B=B)
    for c in d.cells(R1).values():
        for s in scenarios_of(c):
            compare_cell(d, R1, c, s, out)
        if d.rows(R1):
            for p, rec in d.plans(c).items():
                cnt = Counter(MODES[m] for m in rec["modes"])
                out["modes"].append(dict(layer=R1, arm=c.arm, policy=p, **{m: cnt.get(m, 0) for m in MODES}))
    db = Data(stage9, arms, B=B)
    b_cells = {(c.arm, c.truth[1]): c for c in db.cells("B").values()}
    for c in d.cells(R2).values():
        dep = c.truth[1].split("+")[0]
        for s in scenarios_of(c):
            compare_cell(d, R2, c, s, out)
            gh = {p: d.group(R2, c.key(), p, s) for p in c.policies}
            if any(g is None for g in gh.values()):
                continue
            rs = _resampler(gh, d.B)
            for basis in BASES:
                for p in c.policies:
                    if p != "oracle":
                        out["layer_b"].append(dict(layer=R2, arm=c.arm, design=dep, scenario=s, basis=basis,
                                                   measure="regret", policy=p, **_interval(regret(rs, gh, p, basis))))
            bc = b_cells.get((c.arm, dep))
            gb = {p: db.group("B", bc.key(), p, s) for p in c.policies} if bc else {}
            if not gb or any(g is None for g in gb.values()):
                continue
            both = {**{("h", p): g for p, g in gh.items()}, **{("b", p): g for p, g in gb.items()}}
            if any(gh[p]["seeds"].size != gb[p]["seeds"].size for p in c.policies):
                continue                     # a dress run at a smaller R: nothing to pair
            if not all((gh[p]["seeds"] == gb[p]["seeds"]).all() for p in c.policies):
                raise SystemExit(f"R2 and Layer B do not share their seeds: {c.label} {s}")
            rs2 = _resampler(both, d.B)
            hh = {p: both[("h", p)] for p in c.policies}
            bb = {p: both[("b", p)] for p in c.policies}
            for basis in BASES:
                for p in c.policies:
                    if p == "oracle":
                        continue
                    t = _diff(regret(rs2, hh, p, basis), regret(rs2, bb, p, basis))
                    out["vs_layer_b"].append(dict(arm=c.arm, design=dep, scenario=s, basis=basis,
                                                  measure="regret, R2 minus B", policy=p, **_interval(t)))
                    if p in ("P8", "P6"):
                        continue
                    th = _rel(_J(rs2, hh["P8"], basis), _J(rs2, hh[p], basis), _J(rs2, hh["P6"], basis))
                    tb = _rel(_J(rs2, bb["P8"], basis), _J(rs2, bb[p], basis), _J(rs2, bb["P6"], basis))
                    out["vs_layer_b"].append(dict(arm=c.arm, design=dep, scenario=s, basis=basis,
                                                  measure=f"P8-vs-{p}, R2 minus B", policy="P8",
                                                  **_interval(_diff(th, tb))))
    return out


def _lam_alpha(cell) -> tuple:
    vals = dict(cell.spec.values)
    return float(vals.get("lam", stats.LAM)), float(vals.get("alpha", stats.ALPHA_CVAR))


def _J_at(rs, g, basis, lam, alpha):
    return rs.J(g[f"C_{basis}"], g[f"Lam_{basis}"], lam, alpha)


def compare_tail(d, layer, cell, scen, out) -> None:
    """Run D: the J of each policy, G and P8 against P6, each at the cell's own lambda and alpha (ADR 0029, 3)."""
    groups = {p: d.group(layer, cell.key(), p, scen) for p in cell.policies}
    groups = {p: g for p, g in groups.items() if g is not None}
    if set(groups) != {"P6", "P8"}:
        return
    lam, alpha = _lam_alpha(cell)
    rs = _resampler(groups, d.B)
    head = dict(layer=layer, label=cell.label, arm=cell.arm, scenario=scen, lam=lam, alpha=alpha)
    for basis in BASES:
        Js = {p: _J_at(rs, g, basis, lam, alpha) for p, g in groups.items()}
        for p, g in groups.items():
            out["groups"].append(dict(head, policy=p, basis=basis, R=int(g["seeds"].size),
                                      invalid=int((~g["valid"]).sum()), **_interval(Js[p])))
        iv = _interval(_rel(Js["P8"], Js["P6"], Js["P6"]))
        out["paired"].append(dict(head, basis=basis, comparison="P8-vs-P6", reference="P6", **iv,
                                  cls=stats.classify(iv["lo"], iv["hi"])))
        out["paired"].append(dict(head, basis=basis, comparison="G", reference="P6",
                                  **_interval(_ratio(_diff(Js["P6"], Js["P8"]), Js["P6"])), cls=""))


def run_sensitivity(root: Path, layers=(RC, RD), arms=design.LLM_ARMS, B: int = stats.B_REPORT,
                    stage9: Path = STAGE9) -> dict:
    out = {t: [] for t in ("groups", "paired", "criteria", "modes", "modes_tasks", "vs_layer_a")}
    d = Data(root, arms, B=B)
    da = Data(stage9, arms, B=B)
    a_cells = {c.arm: c for c in da.cells("A").values()}
    for layer in layers:
        for c in d.cells(layer).values():
            lam, alpha = _lam_alpha(c)
            for s in scenarios_of(c):
                if layer == RD:
                    compare_tail(d, layer, c, s, out)
                else:
                    compare_cell(d, layer, c, s, out)
                gs = {p: d.group(layer, c.key(), p, s) for p in c.policies}
                ac = a_cells.get(c.arm)
                ga = {p: da.group("A", ac.key(), p, s) for p in c.policies} if ac else {}
                if any(g is None for g in gs.values()) or not ga or any(g is None for g in ga.values()):
                    continue
                if any(gs[p]["seeds"].size != ga[p]["seeds"].size for p in c.policies):
                    continue                      # a dress run at a smaller R: nothing to pair
                if not all((gs[p]["seeds"] == ga[p]["seeds"]).all() for p in c.policies):
                    raise SystemExit(f"{layer} and Layer A do not share their seeds: {c.label} {s}")
                both = {**{("s", p): g for p, g in gs.items()}, **{("a", p): g for p, g in ga.items()}}
                rs = _resampler(both, d.B)
                for basis in BASES:
                    Js = {p: _J_at(rs, both[("s", p)], basis, lam, alpha) for p in c.policies}
                    Ja = {p: _J_at(rs, both[("a", p)], basis, stats.LAM, stats.ALPHA_CVAR) for p in c.policies}
                    g_s = _ratio(_diff(Js["P6"], Js["P8"]), Js["P6"])
                    g_a = _ratio(_diff(Ja["P6"], Ja["P8"]), Ja["P6"])
                    out["vs_layer_a"].append(dict(layer=layer, label=c.label, arm=c.arm, scenario=s, basis=basis,
                                                  measure="G, run minus Layer A", **_interval(_diff(g_s, g_a))))
                    if "P4" in c.policies:
                        t_s = _rel(Js["P8"], Js["P4"], Js["P6"])
                        t_a = _rel(Ja["P8"], Ja["P4"], Ja["P6"])
                        out["vs_layer_a"].append(dict(layer=layer, label=c.label, arm=c.arm, scenario=s, basis=basis,
                                                      measure="P8-vs-P4, run minus Layer A",
                                                      **_interval(_diff(t_s, t_a))))
            inst = d.instance(c.spec)
            for p, rec in d.plans(c).items():
                modes = [MODES[m] for m in rec["modes"]]
                cnt = Counter(modes)
                out["modes"].append(dict(layer=layer, label=c.label, arm=c.arm, policy=p, lam=lam, alpha=alpha,
                                         planned_load=rec.get("planned_load"),
                                         **{m: cnt.get(m, 0) for m in MODES}))
                for task, m in zip(inst.task_ids, modes):
                    out["modes_tasks"].append(dict(layer=layer, label=c.label, arm=c.arm, policy=p, task=task, mode=m))
    return out


def write(out: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data in out.items():
        path = folder / f"{name}.csv"
        keys = []
        for r in data:
            keys += [k for k in r if k not in keys]
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys or ["empty"], lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        rows.append(dict(table=name, rows=len(data), bytes=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    with open(folder / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["table", "rows", "bytes", "sha256"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="opus,gemini,luna")
    ap.add_argument("--B", type=int, default=stats.B_REPORT)
    ap.add_argument("--layers", default=f"{R1},{R2}", help="R1,R2 (ADR 0027) or the sensitivity layers (ADR 0029)")
    a = ap.parse_args(argv)
    arms = tuple(x for x in a.arms.split(",") if x)
    layers = tuple(x for x in a.layers.split(",") if x)
    if set(layers) <= {RC, RD}:
        out = run_sensitivity(a.store, layers, arms, a.B)
    elif set(layers) == {R1, R2}:
        out = run(a.store, arms, a.B)
    else:
        raise SystemExit(f"unknown layer set {layers}")
    write(out, a.out)
    print(", ".join(f"{k} {len(v)}" for k, v in out.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
