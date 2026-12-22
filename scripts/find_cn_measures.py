"""List the EU acts that change goods classification: sources (a) and (b) of archetype A2 (ADR 0017).

EUR-Lex answers scripted requests with a bot check, so the acts are found through the EU Publications
Office's public SPARQL endpoint (Cellar), which holds the same metadata:
  (a) Commission Implementing Regulations "concerning the classification of certain goods in the
      Combined Nomenclature";
  (b) the annual Implementing Regulation "amending Annex I to Council Regulation (EEC) No 2658/87
      on the tariff and statistical nomenclature and on the Common Customs Tariff" (the CN of the
      next year).

Output: data/raw/eurlex/cn-measures-<access date>.csv (celex, date, kind, title). Titles are EU
legislation metadata (Commission Decision 2011/833/EU, CC BY 4.0).

No e-mail address is sent: the User-Agent is the generic project string.

Usage (from the project root):
    python scripts/find_cn_measures.py [--from-year 2025]
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
USER_AGENT = "sc-task-allocation/0.1 (CN measures)"
OUT = Path("data/raw/eurlex")

QUERY = """
PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT DISTINCT ?celex ?date ?title WHERE {{
  ?work cdm:resource_legal_id_celex ?celex .
  ?work cdm:work_date_document ?date .
  ?exp cdm:expression_belongs_to_work ?work .
  ?exp cdm:expression_title ?title .
  ?exp cdm:expression_uses_language <http://publications.europa.eu/resource/authority/language/ENG> .
  FILTER(STRSTARTS(STR(?celex), "3") && SUBSTR(STR(?celex), 6, 1) = "R" && xsd:integer(SUBSTR(STR(?celex), 2, 4)) >= {year})
  FILTER({condition})
}} ORDER BY ?date
"""
KINDS = {
    "classification": 'CONTAINS(LCASE(STR(?title)), "concerning the classification of certain goods in the combined nomenclature")',
    # The registry's titles use non-breaking spaces ("Annex\xa0I", "No\xa02658/87"), so match on
    # words that are separated by ordinary spaces.
    "cn-amendment": 'CONTAINS(LCASE(STR(?title)), "amending annex") && '
                    'CONTAINS(LCASE(STR(?title)), "tariff and statistical nomenclature")',
}


def run(query: str) -> list[dict]:
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "application/sparql-results+json"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["results"]["bindings"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-year", type=int, default=2025)
    a = ap.parse_args()
    rows = []
    for kind, condition in KINDS.items():
        for b in run(QUERY.format(year=a.from_year, condition=condition)):
            rows.append({"celex": b["celex"]["value"], "date": b["date"]["value"][:10], "kind": kind,
                         "title": b["title"]["value"]})
    rows.sort(key=lambda r: (r["date"], r["celex"]))
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"cn-measures-{date.today():%Y-%m-%d}.csv"
    with target.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["celex", "date", "kind", "title"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["celex"], r["date"], r["kind"])
    print(f"{len(rows)} acts -> {target}")


if __name__ == "__main__":
    main()
