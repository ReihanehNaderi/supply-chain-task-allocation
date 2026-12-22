"""Snapshot the European Binding Tariff Information (EBTI) daily publications (ADR 0017).

The European Commission publishes every BTI decision issued, amended or invalidated as one ZIP file
per day, each holding one CSV. The publication page lists only the last 30 days, so a snapshot must
be taken at least every four weeks until the Stage 5 instances are drawn. The script is idempotent:
a file already in the manifest is not downloaded again.

Files are saved unedited as data/raw/ebti/daily/EBTI_<publication date>.zip. Each download gets one
row in data/raw/ebti/manifest.csv: publication date and time, file, SHA-256, size, number of CSV
rows, UTC access time. Failures are logged in the manifest with an empty hash, never retried away.

With --full, one attempt is made at the complete archive ("Download All BTIs"). It is large, so it
goes to and is recorded in the same manifest.

Licence: Commission reuse policy (Decision 2011/833/EU), CC BY 4.0. Source: European Commission,
DG TAXUD, EBTI database. Attribution and access dates: the data sources in the README.

No e-mail address is sent: the User-Agent is the generic project string.

Usage (from the project root):
    python scripts/fetch_ebti.py [--full]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "sc-task-allocation/0.1 (EBTI snapshot)"
BASE = "https://ec.europa.eu/taxation_customs/dds2/ebti/"
LIST_PAGE = BASE + "daily_publications.jsp"
DAILY = BASE + "ebti_export_management.jsp?publicationDate={date}&message=extract"
FULL = BASE + "ebti_export_management.jsp?message=extractFull"
OUT = Path("data/raw/ebti")
FULL_OUT = Path("data/raw/ebti-full")
MANIFEST = OUT / "manifest.csv"
FIELDS = ["publication", "file", "sha256", "bytes", "csv_rows", "accessed_utc", "note"]


def get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def csv_rows(payload: bytes) -> int:
    """Number of BTI records (descriptions span several lines, so lines are not records)."""
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        return sum(sum(1 for _ in csv.DictReader(io.StringIO(z.read(n).decode("utf-8-sig"))))
                   for n in z.namelist() if n.lower().endswith(".csv"))


def manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    with MANIFEST.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def append(row: dict) -> None:
    new = not MANIFEST.exists()
    with MANIFEST.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def publications() -> list[str]:
    page = get(LIST_PAGE).decode("utf-8", "replace")
    dates = re.findall(r"publicationDate=([0-9]{4}-[0-9]{2}-[0-9]{2}[ %0-9A-F:]*?)(?:&|&amp;)", page)
    return sorted({urllib.parse.unquote(d).strip() for d in dates})


def fetch_daily() -> tuple[int, int]:
    done = {r["publication"] for r in manifest() if r["sha256"]}
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    new = failed = 0
    for pub in publications():
        if pub in done:
            continue
        name = "EBTI_" + re.sub(r"[^0-9]", "", pub) + ".zip"
        url = DAILY.format(date=urllib.parse.quote(pub, safe=":-"))
        try:
            payload = get(url)
            rows = csv_rows(payload)
            (OUT / "daily" / name).write_bytes(payload)
            append({"publication": pub, "file": f"daily/{name}", "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload), "csv_rows": rows, "accessed_utc": now(), "note": ""})
            new += 1
        except Exception as exc:  # recorded, not retried
            append({"publication": pub, "file": "", "sha256": "", "bytes": 0, "csv_rows": 0,
                    "accessed_utc": now(), "note": f"failed: {type(exc).__name__}: {exc}"[:200]})
            failed += 1
        time.sleep(1.0)
    return new, failed


def fetch_full() -> str:
    FULL_OUT.mkdir(parents=True, exist_ok=True)
    target = FULL_OUT / f"EBTI_full_{datetime.now(timezone.utc):%Y%m%d}.zip"
    try:
        payload = get(FULL, timeout=3600)
        target.write_bytes(payload)
        rows = csv_rows(payload)
        append({"publication": "full archive", "file": str(target).replace("\\", "/"),
                "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload), "csv_rows": rows,
                "accessed_utc": now(), "note": "internal (size)"})
        return f"full archive saved: {target} ({len(payload):,} bytes, {rows:,} rows)"
    except Exception as exc:
        append({"publication": "full archive", "file": "", "sha256": "", "bytes": 0, "csv_rows": 0,
                "accessed_utc": now(), "note": f"failed: {type(exc).__name__}: {exc}"[:200]})
        return f"full archive failed: {type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="one attempt at the complete archive")
    a = ap.parse_args()
    new, failed = fetch_daily()
    print(f"daily files: {new} new, {failed} failed; manifest: {MANIFEST}")
    if a.full:
        print(fetch_full())


if __name__ == "__main__":
    main()
