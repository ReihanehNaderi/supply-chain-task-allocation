"""The audit of the post hoc store of ADR 0027 (Stage 11). It reads the cell rows, the manifests and the
analysis tables; it opens no replication file.

Checks, each one row of `audit.csv` (check, value, ok):
- the integrity of both runs against the design (`experiments.status.audit`, the Stage 9 audit, restricted to
  the post hoc cells): every group present and done, R and seeds, file and manifest hashes, no extra rows,
  no orphan files;
- the analysis tables against their own manifest;
- R1: the lifted planning instance differs between the arms and from each arm's nominal Layer A instance;
- R2: every group uses the seeds of its Layer B counterpart, and `vs_layer_b` has every arm, design,
  scenario and basis (no cell skipped);
- the freeze record of the frozen analysis files still holds (`scripts/analyze.py`, frozen_ok);
- the code that ran: the SHA-256 (line endings normalised) and the modification time of every file the runs and
  the analysis executed, each earlier than its launch in `run-log.txt`;
- the achieved precision: the largest half-width of P8's paired comparisons per run (ADR 0027, decision 4).

Usage (from the project root):
    python scripts/posthoc_audit.py results/stage11-posthoc
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from experiments import design, status  # noqa: E402

R1, R2 = "posthoc-A-lifted", "posthoc-B-holdeA"
STAGE9 = ROOT / "results" / "stage9"
RUN_CODE = ("src/simulation/perturb.py", "src/experiments/design.py", "src/experiments/status.py",
            "scripts/stage9_run.py")
ANALYSIS_CODE = ("scripts/posthoc_analysis.py", "src/experiments/analysis.py", "src/experiments/stats.py")


def norm_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def launches(log: Path) -> dict:
    """The start times written by the launcher: the first layer and the analysis."""
    text = log.read_text(encoding="utf-8-sig")
    first = re.search(r"--- layer \S+ started (\S+)", text)
    ana = re.search(r"--- analysis started (\S+)", text)
    return {"runs": dt.datetime.fromisoformat(first.group(1)) if first else None,
            "analysis": dt.datetime.fromisoformat(ana.group(1)) if ana else None}


CODE_FILE = "code-hashes.csv"     # the SHA-256 of the code that ran, recorded once, at the first audit of a store


def recorded_code(root: Path, launch: dict) -> tuple:
    """(rows, newly recorded). The first audit of a store hashes the code that ran and checks that each file is
    older than its launch, then records the hashes in the store; later audits read that record, so that later
    no-op edits of the code (for instance a new layer) do not void an earlier store's provenance."""
    path = Path(root) / CODE_FILE
    if path.is_file():
        return read_csv(path), False
    rows = []
    for group, files, start in (("runs", RUN_CODE, launch["runs"]), ("analysis", ANALYSIS_CODE, launch["analysis"])):
        for rel in files:
            f = ROOT / rel
            mtime = dt.datetime.fromtimestamp(f.stat().st_mtime)
            rows.append(dict(group=group, file=rel, sha256=norm_hash(f),
                             older_than_launch=str(start is not None and mtime < start)))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "file", "sha256", "older_than_launch"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows, True


def audit(root: Path, layers=(R1, R2), stage9: Path = STAGE9) -> list:
    """The checks of the module docstring for the post hoc store `root` holding `layers` (ADR 0027: R1 and R2;
    ADR 0029: the sensitivity layers)."""
    root, out = Path(root), []

    def add(check, value, ok):
        out.append(dict(check=check, value=value, ok=bool(ok)))

    cells = [c for name in layers for c in design.cells(name)]
    a = status.audit(root, {"A": 300, "B": 300}, cells=cells)
    for lay in a["layers"]:
        add(f"{lay['layer']}: groups done", f"{lay['done']}/{lay['groups']}", lay["done"] == lay["groups"])
        add(f"{lay['layer']}: failed, missing or bad", lay["failed"] + lay["missing"] + lay["bad"],
            lay["failed"] + lay["missing"] + lay["bad"] == 0)
        add(f"{lay['layer']}: replications", lay["replications"], lay["replications"] > 0)
    add("problems (R, seeds, row or manifest hash, missing file)", a["n_problems"], a["n_problems"] == 0)
    add("rows the design does not define", a["extra_rows"], a["extra_rows"] == 0)
    add("groups written more than once", a["rewritten"], True)
    add("files whose manifest entries disagree", a["manifest_changed"], a["manifest_changed"] == 0)
    add("raw files no row names", a["orphans"], a["orphans"] == 0)
    add("commit recorded by the rows", ";".join(sorted(a["provenance"]["commit"])), len(a["provenance"]["commit"]) == 1)
    add("python, numpy, scipy, highs", "; ".join(",".join(sorted(a["provenance"][k])) for k in
                                               ("python", "numpy", "scipy", "highs")), True)

    ana = root / "analysis"
    man = {m["table"]: m for m in read_csv(ana / "manifest.csv")}
    bad = [t for t, m in man.items() if hashlib.sha256((ana / f"{t}.csv").read_bytes()).hexdigest() != m["sha256"]]
    add("analysis tables equal their manifest", f"{len(man) - len(bad)}/{len(man)}", not bad)

    rows = {}
    for f in root.glob("cells-*.csv"):
        for r in read_csv(f):
            rows[(r["layer"], r["arm"], r["label"], r["policy"], r["scenario"])] = r
    if R1 in layers:
        lifted = {r["arm"]: r["plan_instance"] for k, r in rows.items() if k[0] == R1 and r["policy"] == "P8"}
        add("R1: lifted instances distinct across arms", len(set(lifted.values())),
            len(set(lifted.values())) == len(lifted))
        nominal = {r["arm"]: r["plan_instance"] for r in read_csv(stage9 / "cells-A.csv") if r["policy"] == "P8"}
        same = [arm for arm in lifted if lifted[arm] == nominal.get(arm)]
        add("R1: lifted instance differs from the nominal Layer A instance",
            f"{len(lifted) - len(same)}/{len(lifted)}", not same)
    if R2 in layers:
        b = {(r["arm"], r["label"].split(":", 1)[1], r["policy"], r["scenario"]): r
             for r in read_csv(stage9 / "cells-B.csv")}
        pairs, mismatch = 0, 0
        for k, r in rows.items():
            if k[0] != R2:
                continue
            dep = r["label"].split(":", 1)[1].replace(design.HOLD_EA, "")
            m = b.get((r["arm"], dep, r["policy"], r["scenario"]))
            pairs += 1
            if m is None or (m["seed_first"], m["seed_last"], m["R"]) != (r["seed_first"], r["seed_last"], r["R"]):
                mismatch += 1
        add("R2: groups with the seeds and R of their Layer B counterpart", f"{pairs - mismatch}/{pairs}",
            mismatch == 0)
        v = read_csv(ana / "vs_layer_b.csv")
        combos = {(r["arm"], r["design"], r["scenario"], r["basis"]) for r in v}
        want = len(design.LLM_ARMS) * 2 * 2 * 2
        add("R2: arm-design-scenario-basis combinations in vs_layer_b", f"{len(combos)}/{want}", len(combos) == want)
    sens = [x for x in layers if x not in (R1, R2)]
    if sens:
        la = {(r["arm"], r["policy"], r["scenario"]): r for r in read_csv(stage9 / "cells-A.csv")}
        pairs, mismatch = 0, 0
        for k, r in rows.items():
            if k[0] not in sens:
                continue
            m = la.get((r["arm"], r["policy"], r["scenario"]))
            pairs += 1
            if m is None or (m["seed_first"], m["seed_last"], m["R"]) != (r["seed_first"], r["seed_last"], r["R"]):
                mismatch += 1
        add("sensitivity groups with the seeds and R of their Layer A counterpart", f"{pairs - mismatch}/{pairs}",
            pairs > 0 and mismatch == 0)

    from analyze import frozen_ok
    ok, msg = frozen_ok()
    add("freeze record of the frozen analysis files", msg, ok)

    log = (root / "run-log.txt").read_text(encoding="utf-8-sig")
    clean = "Users" not in log and "python.exe" not in log
    add("the public run log names no local path", "clean" if clean else "local path found", clean)
    code, new = recorded_code(root, launches(root / "run-log.txt"))
    for r in code:
        add(f"code of the {r['group']}: {r['file']}", r["sha256"] + (" (recorded now)" if new else " (as recorded)"),
            r["older_than_launch"] == "True")

    paired = read_csv(ana / "paired.csv")
    for layer in layers:
        for what, keep in (("G", lambda c: c == "G"),
                           ("P8 against any benchmark", lambda c: c.startswith("P8-vs") and c != "P8-vs-oracle")):
            hw = [(float(r["hi"]) - float(r["lo"])) / 2 for r in paired
                  if r["layer"] == layer and keep(r["comparison"])
                  and r["lo"] not in ("", "nan") and r["hi"] not in ("", "nan")]
            add(f"{layer}: largest half-width of {what} (share of J(P6))", round(max(hw), 6) if hw else "none",
                bool(hw))
    return out


def write(rows: list, root: Path) -> Path:
    path = Path(root) / "audit.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["check", "value", "ok"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--layers", default=f"{R1},{R2}", help="the post hoc layers the store holds")
    a = ap.parse_args(argv)
    rows = audit(a.store, tuple(x for x in a.layers.split(",") if x))
    path = write(rows, a.store)
    for r in rows:
        print(f"{'ok ' if r['ok'] else 'BAD'}  {r['check']}: {r['value']}")
    print(f"wrote {path} ({sum(not r['ok'] for r in rows)} failed checks)")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
