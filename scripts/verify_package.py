"""Verify the integrity of this package: every hash it records, checked against the files.

1. **The frozen analysis code.** The four files of `data/experiments/analysis-freeze.json`, fixed before any calibrated
   run, are hashed with CRLF replaced by LF, as when they were frozen.
2. **Every result table.** Each table listed in a result folder's `manifest.csv` (table, rows, bytes, SHA-256),
   hashed byte for byte.
3. **The code of the post hoc and sensitivity runs** (`code-hashes.csv` in each run folder). Two files,
   `src/experiments/design.py` and `scripts/posthoc_analysis.py`, were extended after the post hoc runs, for the
   sensitivity runs; their post hoc hashes therefore differ, which is reported as known. The sensitivity hashes cover
   the extended versions.
4. **The raw simulation output, when present.** Each raw file listed in a run folder's `manifest.csv` (file, SHA-256,
   bytes). The raw output is not in this repository; the corresponding author provides it on request (see the
   README), or the code regenerates it.

Usage (from the root of the package):
    python scripts/verify_package.py [--raw]      # --raw: also hash every raw file (fails if one is missing)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "data" / "experiments" / "analysis-freeze.json"
TABLE_FOLDERS = ["results/stage9/analysis", "results/stage9/analysis-extra", "results/stage9/analysis-extra-oat",
                 "results/stage9/analysis-exploratory", "results/stage9/analysis-original",
                 "results/stage11-posthoc/analysis", "results/stage11-sensitivity/analysis", "results/stage11-review"]
RUN_FOLDERS = ["results/stage9", "results/stage11-posthoc", "results/stage11-sensitivity"]
KNOWN = {("results/stage11-posthoc", "src/experiments/design.py"),
         ("results/stage11-posthoc", "scripts/posthoc_analysis.py")}


def sha(path: Path, lf: bool = False) -> str:
    data = Path(path).read_bytes()
    if lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def rows(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def check_frozen() -> list:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    return [f"frozen file changed: {f}" for f, h in freeze["files"].items() if sha(ROOT / f, lf=True) != h]


def check_tables() -> tuple[int, list]:
    n, problems = 0, []
    for folder in TABLE_FOLDERS:
        for r in rows(ROOT / folder / "manifest.csv"):
            n += 1
            p = ROOT / folder / f"{r['table']}.csv"
            if not p.is_file():
                problems.append(f"missing table: {folder}/{r['table']}.csv")
            elif sha(p) != r["sha256"]:
                problems.append(f"table changed: {folder}/{r['table']}.csv")
    return n, problems


def check_run_code() -> tuple[list, list]:
    problems, known = [], []
    for folder in ("results/stage11-posthoc", "results/stage11-sensitivity"):
        for r in rows(ROOT / folder / "code-hashes.csv"):
            p = ROOT / r["file"]
            ok = p.is_file() and r["sha256"] in (sha(p), sha(p, lf=True))
            if not ok:
                (known if (folder, r["file"]) in KNOWN else problems).append(f"{folder}: {r['file']}")
    return problems, known


def check_raw() -> tuple[int, list]:
    n, problems = 0, []
    for folder in RUN_FOLDERS:
        for r in rows(ROOT / folder / "manifest.csv"):
            n += 1
            p = ROOT / folder / r["file"]
            if not p.is_file():
                problems.append(f"missing raw file: {folder}/{r['file']}")
            elif sha(p) != r["sha256"]:
                problems.append(f"raw file changed: {folder}/{r['file']}")
    return n, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", action="store_true")
    a = ap.parse_args()
    problems = check_frozen()
    print(f"frozen analysis code: {'ok' if not problems else 'CHANGED'} (4 files)")
    n, p = check_tables()
    problems += p
    print(f"result tables: {n - len(p)} of {n} match their manifests")
    p, known = check_run_code()
    problems += p
    print(f"run code: {'ok' if not p else 'CHANGED'}; known (extended after the post hoc runs): {', '.join(known) or 'none'}")
    if a.raw:
        n, p = check_raw()
        problems += p
        print(f"raw output: {n - len(p)} of {n} files match their manifests")
    for q in problems:
        print("  " + q)
    print("verified" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
