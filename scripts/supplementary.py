"""Pre-specified quantities that the frozen analysis does not tabulate (ADR 0023, decision 7).

ADR 0022 and the proofs in online supplement S1 promise four reports that none of the 19 frozen tables contains. This
script computes them from the stored replications, the plan cache and the frozen `groups` table, with the
frozen statistics (`experiments.stats`: the paired bootstrap, BCa, B = 10,000, seed 20261123), imported and
never edited. Every output is descriptive: no Holm family, no verdict.

- extra_milp: J_sim (groups.csv, each basis) beside the MILP-evaluated J of the same plan (plan cache, by
  plan_hash), with the relative gap (J_milp - J_sim) / J_sim, per Layer A group. Reported, never closed
  (ADR 0022, decision 2).
- extra_rq: realised review quality, the mean of delta, catch and override in normal and in episode months,
  per Layer A group; and in the regime change the paired with-surge minus no-surge difference of the
  episode values (ADR 0022, decision 3; the proofs in online supplement S1, P-v).
- extra_ops: the truncation share (all echelons and families, and per echelon) and the mean M4 completion
  over the tasks run as M4, per Layer A group (ADR 0022, decision 3).
- extra_h2: the realised mean delta of the P6 and P8 plans at each Layer C point and their paired
  difference P8 - P6, beside H2 (ADR 0022, decision 6).

With --oat (ADR 0023, decision 7, item 5, added in Stage 10), it writes only
analysis-extra-oat/: the frozen `analysis.compare_cell` called on every OAT cell, which the frozen analysis never
does, so that the OAT levels enter the map of where P8 does not win with intervals and classes.

Blinding: on a calibrated store (run-options.json with synthetic = false) the script refuses to run without
--unblind, which is given only in Stage 10. It logs row counts only.

Usage (from the project root):
    python scripts/supplementary.py results/stage9-dress --out <dir>        # synthetic store
    python scripts/supplementary.py results/stage9 --unblind                 # Stage 10
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiments import reporting, stats  # noqa: E402
from experiments.store import Store  # noqa: E402

RQ = ("delta", "catch", "override")
EPISODE_PAIR = ("regime", "regime-nosurge")


def done_rows(store: Store, layer: str) -> list:
    """The last row of each finished group of a layer that has a replication file."""
    last = {}
    for r in store.rows(layer):
        last[(r["cell"], r["policy"], r["scenario"])] = r
    return [r for r in last.values() if r["status"] == "done" and r.get("file")]


def plan_map(root: Path) -> dict:
    """plan_hash -> the MILP-evaluated J record of that plan, from every file of the plan cache."""
    out = {}
    for f in sorted((root / "raw" / "plans").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for rec in d.values():
            if isinstance(rec, dict) and rec.get("plan_hash") and rec.get("milp_J"):
                out[rec["plan_hash"]] = rec["milp_J"]
    return out


class Boot:
    """One Resampler per replication count, so that every group with R replications shares its indices."""

    def __init__(self, B: int):
        self.B, self._r = B, {}

    def of(self, R: int) -> stats.Resampler:
        if R not in self._r:
            self._r[R] = stats.Resampler(R, self.B)
        return self._r[R]

    def mean(self, x) -> dict:
        """Estimate and BCa interval of the mean of x over its finite replications."""
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return dict(n=0, estimate=float("nan"), lo=float("nan"), hi=float("nan"))
        if x.size == 1:
            return dict(n=1, estimate=float(x[0]), lo=float("nan"), hi=float("nan"))
        est, boot, jack = self.of(x.size).mean(x)
        lo, hi = stats.bca(est, boot, jack)
        return dict(n=int(x.size), estimate=est, lo=lo, hi=hi)


def _ident(r: dict) -> dict:
    return dict(layer=r["layer"], label=r["label"], arm=r["arm"], scenario=r["scenario"], policy=r["policy"])


def extra_milp(store: Store, groups: list, plans: dict) -> list:
    jsim = {(g["layer"], g["label"], g["scenario"], g["policy"], g["basis"]): reporting.num(g["estimate"])
            for g in groups}
    out = []
    for r in done_rows(store, "A"):
        m = plans.get(r["plan_hash"])
        for basis in ("base", "L"):
            js = jsim.get((r["layer"], r["label"], r["scenario"], r["policy"], basis), float("nan"))
            jm = float(m["objective"]) if m else float("nan")
            out.append(dict(_ident(r), basis=basis, plan_hash=r["plan_hash"], J_sim=js, J_milp=jm,
                            J_milp_expected=float(m["expected"]) if m else float("nan"),
                            J_milp_cvar=float(m["cvar"]) if m else float("nan"),
                            J_milp_fixed=float(m["fixed"]) if m else float("nan"),
                            rel_gap=(jm - js) / js if np.isfinite(js) and js != 0 and np.isfinite(jm) else float("nan")))
    return out


def extra_rq_ops(store: Store, boot: Boot) -> tuple:
    rq, ops, episode = [], [], {}
    for r in done_rows(store, "A"):
        z = store.load_group(store.root / r["file"])
        for period, key in (("normal", "rq_normal"), ("episode", "rq_episode")):
            arr = np.asarray(z[key], dtype=float)
            for j, measure in enumerate(RQ):
                rq.append(dict(_ident(r), period=period, measure=measure, **boot.mean(arr[:, j])))
        if r["scenario"] in EPISODE_PAIR:
            episode[(r["label"], r["policy"], r["scenario"])] = (np.asarray(z["seeds"]), np.asarray(z["rq_episode"], float), r)
        tr = np.asarray(z["truncation"], dtype=float)                    # (R, echelons, families)
        ops.append(dict(_ident(r), measure="truncation_share", echelon="all",
                        **boot.mean(np.nanmean(tr.reshape(tr.shape[0], -1), axis=1))))
        for e in range(tr.shape[1]):
            ops.append(dict(_ident(r), measure="truncation_share", echelon=f"E{e + 1}",
                            **boot.mean(np.nanmean(tr[:, e, :], axis=1))))
        m4 = np.asarray(z["m4_completion"], dtype=float)                 # (R, tasks), NaN where not M4
        with warnings.catch_warnings():                               # a replication with no M4 task gives NaN
            warnings.simplefilter("ignore", category=RuntimeWarning)
            per = np.nanmean(m4, axis=1) if m4.size else np.array([])
        ops.append(dict(_ident(r), measure="m4_completion", echelon="all", **boot.mean(per)))
    for (label, policy, scen), (seeds, arr, r) in sorted(episode.items()):
        if scen != EPISODE_PAIR[0] or (label, policy, EPISODE_PAIR[1]) not in episode:
            continue
        seeds0, arr0, _ = episode[(label, policy, EPISODE_PAIR[1])]
        if not np.array_equal(seeds, seeds0):
            raise ValueError(f"unpaired seeds for {label} {policy}: the surge comparison needs common random numbers")
        for j, measure in enumerate(RQ):
            rq.append(dict(_ident(r), scenario="regime minus regime-nosurge", period="episode", measure=measure,
                           **boot.mean(arr[:, j] - arr0[:, j])))
    return rq, ops


def extra_h2(store: Store, boot: Boot) -> list:
    by = {}
    for r in done_rows(store, "C"):
        if r["policy"] in ("P6", "P8") and r["scenario"] == "baseline":
            z = store.load_group(store.root / r["file"])
            by[(r["label"], r["policy"])] = (np.asarray(z["seeds"]), np.asarray(z["rq_normal"], float)[:, 0], r)
    out = []
    for (label, policy), (seeds, d8, r) in sorted(by.items()):
        if policy != "P8" or (label, "P6") not in by:
            continue
        seeds6, d6, _ = by[(label, "P6")]
        if not np.array_equal(seeds, seeds6):
            raise ValueError(f"unpaired seeds at {label}")
        base = dict(layer=r["layer"], label=label, arm=r["arm"])
        out.append(dict(base, measure="delta_P6", **boot.mean(d6)))
        out.append(dict(base, measure="delta_P8", **boot.mean(d8)))
        out.append(dict(base, measure="delta_P8_minus_P6", **boot.mean(d8 - d6)))
    return out


def run(root: Path, out: Path, B: int = stats.B_REPORT, log=print) -> dict:
    root, out = Path(root), Path(out)
    store = Store(root)
    tables = reporting.verified(root / "analysis")                  # the frozen tables, fixed before reading
    groups = reporting.read(tables["groups"])
    boot = Boot(B)
    res = dict(extra_milp=extra_milp(store, groups, plan_map(root)))
    res["extra_rq"], res["extra_ops"] = extra_rq_ops(store, boot)
    res["extra_h2"] = extra_h2(store, boot)
    for name, rows in res.items():
        reporting.write_csv(out / f"{name}.csv", rows)
        log(f"{name}: {len(rows)} rows")
    reporting.write_manifest(out)
    return res


OAT_TABLES = ("extra_oat_paired", "extra_oat_criteria")


def extra_oat(root: Path, B: int = stats.B_REPORT, arms=None) -> dict:
    """ADR 0023, decision 7, item 5: the OAT levels in the map of where P8 does not win (ADR 0022, decision 3).

    The frozen `tornado` gives G at each OAT level as a point estimate only; the frozen `compare_cell`, which gives
    every other layer its intervals and classes, is never called for the OAT layer. This calls it, unchanged, on
    every OAT cell and scenario, with the Data of `analyze.py tables` (B = 10,000, no plan_q override), and keeps
    its paired rows (G and P8 against P6) and its criteria rows (P8 against P6)."""
    from experiments import analysis, design
    data = analysis.Data(root, tuple(arms or design.LLM_ARMS), None, B, None)
    out = {"groups": [], "paired": [], "criteria": []}
    for cell in data.cells("oat").values():
        for scen in analysis.scenarios_of(cell):
            analysis.compare_cell(data, "oat", cell, scen, out)
    return dict(extra_oat_paired=out["paired"], extra_oat_criteria=out["criteria"])


def run_oat(root: Path, out: Path, B: int = stats.B_REPORT, arms=None, log=print) -> dict:
    root, out = Path(root), Path(out)
    reporting.verified(root / "analysis")                            # the frozen tables, fixed before reading
    res = extra_oat(root, B, arms)
    for name in OAT_TABLES:
        reporting.write_csv(out / f"{name}.csv", res[name])
        log(f"{name}: {len(res[name])} rows")
    reporting.write_manifest(out)
    return res


def calibrated(root: Path) -> bool:
    p = Path(root) / "run-options.json"
    return not (p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("synthetic", False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=None, help="bootstrap draws (default: the pre-specified value)")
    ap.add_argument("--unblind", action="store_true", help="required on a calibrated store (Stage 10, Step 2)")
    ap.add_argument("--oat", action="store_true",
                    help="only the OAT tables of ADR 0023, decision 7, item 5 (default out: <store>/analysis-extra-oat)")
    args = ap.parse_args()
    root = Path(args.store)
    if calibrated(root) and not args.unblind:
        ap.error("this is a calibrated store: the supplementary tables are computed only at unblinding "
                 "(Stage 10, Step 2), with --unblind")
    if args.oat:
        out = Path(args.out) if args.out else root / "analysis-extra-oat"
        run_oat(root, out, B=args.B or stats.B_REPORT)
        print(f"wrote {len(OAT_TABLES)} tables and the manifest to {out}")
        return
    out = Path(args.out) if args.out else root / "analysis-extra"
    run(root, out, B=args.B or stats.B_REPORT)
    print(f"wrote 4 tables and the manifest to {out}")


if __name__ == "__main__":
    main()
