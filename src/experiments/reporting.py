"""Shared helpers of the Stage 10 reporting scripts (ADR 0023): table manifests, reading tables, writing CSV.

Not part of the frozen analysis (ADR 0022, decision 13): it never computes a statistic. It only fixes, before a
table is read, what was produced (decision 1 of ADR 0023), and refuses a table whose bytes have changed since.

- write_csv(path, rows): the CSV writer of `scripts/analyze.py` (header from the first row, UTF-8, LF).
- write_manifest(folder): `manifest.csv` with each table's rows, bytes and SHA-256.
- verified(folder): {name: path} of the tables whose SHA-256 matches the manifest; raises on any mismatch.
- read(path): the rows of a table as dicts of strings; num(x): a float, NaN for an empty or non-numeric cell.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

MANIFEST = "manifest.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else ["empty"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _count_rows(path: Path) -> int:
    with open(path, encoding="utf-8", newline="") as fh:
        return max(0, sum(1 for _ in csv.reader(fh)) - 1)


def write_manifest(folder: Path) -> list:
    """Write <folder>/manifest.csv for every *.csv in the folder except the manifest itself."""
    folder = Path(folder)
    rows = [dict(table=p.stem, rows=_count_rows(p), bytes=p.stat().st_size, sha256=sha256(p))
            for p in sorted(folder.glob("*.csv")) if p.name != MANIFEST]
    write_csv(folder / MANIFEST, rows)
    return rows


def manifest(folder: Path) -> dict:
    p = Path(folder) / MANIFEST
    if not p.is_file():
        raise FileNotFoundError(f"no manifest in {folder}: write it before any table is read (ADR 0023, decision 1)")
    return {r["table"]: r for r in read(p)}


def verified(folder: Path) -> dict:
    """{table name: path}, after checking every listed table against its SHA-256."""
    folder = Path(folder)
    out = {}
    for name, r in manifest(folder).items():
        p = folder / f"{name}.csv"
        if not p.is_file() or sha256(p) != r["sha256"]:
            raise ValueError(f"{p} differs from its manifest entry: the table changed after it was fixed")
        out[name] = p
    return out


def read(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")
