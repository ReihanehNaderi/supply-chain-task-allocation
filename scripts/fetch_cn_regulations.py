"""Download the classification regulations listed by find_cn_measures.py and extract their annex rows
(archetype A2, source (a); ADR 0017 decision 4, ADR 0018).

For every regulation of kind "classification" dated on or after --since in the latest
data/raw/eurlex/cn-measures-*.csv:
  1. the English XHTML manifestation is found through the Cellar SPARQL endpoint and saved unedited
     as data/raw/eurlex/xhtml/<celex>.xhtml;
  2. the annex table (column 1 description of the goods, column 2 CN code, column 3 reasons) is
     parsed into data/raw/eurlex/classification-goods.jsonl, one row per good.
With --annex (A2 source (b), ADR 0018 decision 12): the Annex I of CN 2026 ((EU) 2025/1926) and of
CN 2027 ((EU) 2026/2163) are downloaded unedited to data/raw/eurlex-acts/ (about 45 MB, not in the repository;
their URLs and SHA-256 are recorded), the schedule rows (code, description) are read from both, and
every 8-digit code of CN 2026 that CN 2027 deletes is written to data/raw/eurlex/cn-2027-splits.jsonl
with its successor codes (the new codes of the same six-digit subheading), the verbatim rows of the
subheading in both versions, and the chapter notes the new rows cite.
EU legislation is reused under Commission Decision 2011/833/EU (CC BY 4.0).

No e-mail address is sent: the User-Agent is the generic project string.

Usage (from the project root):
    python scripts/fetch_cn_regulations.py [--since 2026-07-01]
    python scripts/fetch_cn_regulations.py --annex
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
USER_AGENT = "sc-task-allocation/0.1 (CN regulations)"
RAW = Path("data/raw/eurlex")
QUERY = """
PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT DISTINCT ?item WHERE {{
  ?work cdm:resource_legal_id_celex "{celex}"^^<http://www.w3.org/2001/XMLSchema#string> .
  ?exp cdm:expression_belongs_to_work ?work .
  ?exp cdm:expression_uses_language <http://publications.europa.eu/resource/authority/language/ENG> .
  ?man cdm:manifestation_manifests_expression ?exp .
  ?man cdm:manifestation_type "xhtml"^^<http://www.w3.org/2001/XMLSchema#string> .
  ?item cdm:item_belongs_to_manifestation ?man .
}}"""


def get(url: str, accept: str, attempts: int = 4) -> bytes:
    """Cellar answers 503 now and then; wait and try again (metadata download, not an LLM call)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    for k in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 502, 503, 504) or k == attempts - 1:
                raise
            time.sleep(10 * (k + 1))
    raise RuntimeError("unreachable")


def xhtml_url(celex: str) -> str | None:
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": QUERY.format(celex=celex),
                                                   "format": "application/sparql-results+json"})
    rows = json.loads(get(url, "application/sparql-results+json"))["results"]["bindings"]
    return rows[0]["item"]["value"] if rows else None


class Tables(HTMLParser):
    """Collects every top-level table as a list of rows of cell texts. A table nested inside a cell
    (the Official Journal sets bulleted lists that way) becomes part of that cell's text."""

    def __init__(self):
        super().__init__()
        self.tables, self._row, self._cell, self._depth, self._cell_depth = [], None, None, 0, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._depth += 1
            if self._cell is None:
                self.tables.append([])
        elif self._cell is not None:
            if tag in ("tr", "td", "th", "p", "br", "div", "li"):
                self._cell.append(" ")
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell, self._cell_depth = [], self._depth

    def handle_endtag(self, tag):
        if tag == "table":
            self._depth -= 1
        elif tag in ("td", "th") and self._cell is not None and self._depth == self._cell_depth:
            self._row.append(re.sub(r"\s+", " ", html.unescape("".join(self._cell))).strip())
            self._cell = None
        elif tag == "tr" and self._cell is None and self._row is not None and self.tables:
            if any(self._row):
                self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def annex_goods(text: str) -> list[dict]:
    """Rows whose second cell is a CN code (4 digits, then 2 + 2 digits, spaces allowed)."""
    p = Tables()
    p.feed(text)
    goods = []
    for table in p.tables:
        for row in table:
            if len(row) >= 3 and re.fullmatch(r"\d{4}\s?\d{2}\s?\d{2}", row[1].replace(" ", " ")):
                goods.append({"description": re.sub(r"\(\s*\*\s*\d+\s*\)", "", row[0]).strip(),
                              "cn8": re.sub(r"\D", "", row[1]), "reasons": row[2]})
    return goods


ANNEXES = {"old": ("32025R1926", "CN 2026"), "new": ("32026R2163", "CN 2027")}
INTERNAL = Path("data/raw/eurlex-acts")
CODE = re.compile(r"\d{4}(?: \d{2}(?: \d{2})?)?")


def schedule_rows(text: str) -> list[dict]:
    """Rows of the CN schedule in reading order: code (4, 6 or 8 digits; empty for an unnumbered
    line such as '– Other:') and description."""
    p = Tables()
    p.feed(text)
    out = []
    for table in p.tables:
        for row in table:
            if len(row) < 2:
                continue
            code = re.sub(r"\s+", " ", row[0].replace("\xa0", " ")).strip()
            desc = re.sub(r"\s+", " ", row[1].replace("\xa0", " ")).strip()
            if CODE.fullmatch(code) or (code == "" and desc[:1] in ("–", "-")):
                out.append({"code": code, "description": desc})
    return out


def subheading_block(rows: list[dict], cn8: str) -> list[dict]:
    """The heading row, the unnumbered lines that introduce the six-digit subheading, and every row of
    that subheading (its unnumbered lines included), verbatim."""
    h4, h6 = cn8[:4], f"{cn8[:4]} {cn8[4:6]}"
    start = next(i for i, r in enumerate(rows) if r["code"] == h6 or r["code"].startswith(h6 + " "))
    end = start
    while end + 1 < len(rows) and (rows[end + 1]["code"].startswith(h6) or rows[end + 1]["code"] == ""):
        end += 1
    while rows[end]["code"] == "":  # a trailing unnumbered line introduces the next subheading
        end -= 1
    first = start
    while first > 0 and rows[first - 1]["code"] == "":
        first -= 1
    if rows[start]["code"] == h6 and h6.endswith(" 00"):  # a heading without subheadings ('7602 00') is its own row
        return rows[first:end + 1]
    heading = next(r for r in reversed(rows[:first]) if r["code"] == h4)
    return [heading] + rows[first:end + 1]


def chapter_note(text: str, chapter: str, number: str) -> str:
    """The text of note <number> of chapter <chapter>, as printed before the chapter's schedule."""
    plain = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).replace("\xa0", " ")
    starts = [m.end() for m in re.finditer(rf"CHAPTER {int(chapter)}\b", plain)]
    for s in starts:
        notes = plain[s:s + 60000]
        m = re.search(rf"(?<![\d.]){number}\. (.+?)(?= {int(number) + 1}\. | Additional notes| Subheading notes| {chapter}01 )",
                      notes)
        if m and "Notes" in notes[:m.start()]:
            return f"{number}. {m.group(1).strip()}"
    raise ValueError(f"note {number} of chapter {chapter} not found")


def annex_splits() -> list[dict]:
    INTERNAL.mkdir(parents=True, exist_ok=True)
    rows, texts, src = {}, {}, {}
    for key, (celex, label) in ANNEXES.items():
        path = INTERNAL / f"{celex}.xhtml"
        url = xhtml_url(celex)
        if not path.exists():
            path.write_bytes(get(url, "application/xhtml+xml"))
        raw = path.read_bytes()
        texts[key] = raw.decode("utf-8")
        rows[key] = schedule_rows(texts[key])
        src[key] = {"celex": celex, "label": label, "url": url, "sha256": hashlib.sha256(raw).hexdigest(),
                    "bytes": len(raw)}
    old8 = {r["code"].replace(" ", "") for r in rows["old"] if len(r["code"]) == 10}
    new8 = {r["code"].replace(" ", "") for r in rows["new"] if len(r["code"]) == 10}
    gone, added = sorted(old8 - new8), sorted(new8 - old8)
    out = []
    for code in gone:
        successors = [a for a in added if a[:6] == code[:6]]
        assert len(successors) >= 2, f"{code} is not split: {successors}"
        new_block = subheading_block(rows["new"], code)
        cited = sorted(set(re.findall(r"Note (\d+) to this Chapter", " ".join(r["description"] for r in new_block))))
        out.append({"deleted": code, "successors": successors,
                    "successor_rows": [r for r in new_block if r["code"].replace(" ", "") in successors],
                    "old_block": subheading_block(rows["old"], code), "new_block": new_block,
                    "notes": [chapter_note(texts["new"], code[:2], n) for n in cited],
                    "source_old": src["old"], "source_new": src["new"]})
    assert len(gone) == 17 and all(len(s["successors"]) >= 2 for s in out), (len(gone), "deleted codes")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-07-01")
    ap.add_argument("--annex", action="store_true", help="CN 2026 vs CN 2027: the split table of A2 (b)")
    a = ap.parse_args()
    if a.annex:
        splits = annex_splits()
        target = RAW / "cn-2027-splits.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as fh:
            for s in splits:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        for s in splits:
            print(s["deleted"], "->", s["successors"], "| notes", len(s["notes"]),
                  "| old rows", len(s["old_block"]), "new rows", len(s["new_block"]))
        print(f"{len(splits)} deleted codes, all split -> {target}")
        return
    measures = sorted(RAW.glob("cn-measures-*.csv"))[-1]
    with measures.open(encoding="utf-8", newline="") as fh:
        regs = [r for r in csv.DictReader(fh) if r["kind"] == "classification" and r["date"] >= a.since]
    (RAW / "xhtml").mkdir(parents=True, exist_ok=True)
    out = []
    for reg in regs:
        url = xhtml_url(reg["celex"])
        if not url:
            print(reg["celex"], "no English XHTML in Cellar")
            continue
        raw = get(url, "application/xhtml+xml")
        (RAW / "xhtml" / f"{reg['celex']}.xhtml").write_bytes(raw)
        goods = annex_goods(raw.decode("utf-8"))
        for k, g in enumerate(goods, 1):
            out.append({"celex": reg["celex"], "date": reg["date"], "row": k, "source": url, **g})
        print(reg["celex"], reg["date"], f"{len(goods)} goods", [g["cn8"] for g in goods])
    with (RAW / "classification-goods.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} goods from {len(regs)} regulations (from {measures.name}) -> {RAW / 'classification-goods.jsonl'}")


if __name__ == "__main__":
    main()
