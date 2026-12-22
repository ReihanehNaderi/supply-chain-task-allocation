"""Profile the EBTI snapshot for the classification archetypes A1 and A2 (ADR 0017).

Reads every daily ZIP listed in data/raw/ebti/manifest.csv (written by scripts/fetch_ebti.py) and
reports what the Stage 5 instance pool can contain. Nothing is sampled here; the samples and their
sizes are fixed in the Stage 5 ADR.

Reported:
  - records and unique BTI references (a reference reappears when it is amended or invalidated;
    the latest publication of each reference is kept);
  - status, invalidation reason (meanings: DG TAXUD, Administrative Guidance on the BTI Process,
    14/03/2024, Annex 4, pp. 56-57), language, issuing country, HS chapter, month of issue;
  - code depth: TARIC10, CN8 and HS6 are read from NOMENCLATURE_CODE (digits, then asterisks);
  - leakage screen on DESCRIPTION_OF_GOODS: a nomenclature-code pattern, or a heading / chapter
    term in an EU language. Only the description is ever shown to a model; the justification and
    the keywords are never shown;
  - duplicates: identical descriptions after normalisation;
  - the A1 pool: VALID, issued in the snapshot window, no leakage flag, one per duplicate group;
  - A2 feasibility: invalidations with reason 62 (CJEU ruling, EU measure or guidance) or 61
    (nomenclature code change), and whether their justification names the measure.

Output: a Markdown report (default) and a JSON summary next
to it. Third-party text is not copied into the report: it holds counts and codes only.

With --archive PATH, the complete archive ("Download All BTIs", one CSV per year of issue) is
streamed instead and counted by year of issue: records, status, invalidation reasons, Nordic and
English records. The share of reason 64 among the decisions of a year is a lower bound on the rate
of classification errors that customs authorities detect in their own decisions.

Usage (from the project root):
    python scripts/profile_ebti.py [--out results/ebti-profile.md]
    python scripts/profile_ebti.py --archive \
        --out results/ebti-archive-profile.md
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import re
import statistics
import unicodedata
import zipfile
from pathlib import Path

RAW = Path("data/raw/ebti")
REASONS = {
    "50": "invalidated (historical decisions; no longer used)",
    "55": "annulled",
    "61": "nomenclature code change (set automatically)",
    "62": "CJEU ruling, EU measure or guidance",
    "63": "national legal measure",
    "64": "incorrect classification",
    "65": "reason other than classification",
    "66": "limited validity of the code at issue",
    "68": "EORI number change",
    "98": "invalidated due to Brexit",
    "100": "corrected for historical data (no longer used)",
}
# A nomenclature code written in the text: 4 digits followed by 2-6 more, with optional separators.
CODE_PATTERN = re.compile(r"(?<!\d)\d{4}[ .]?\d{2}(?:[ .]?\d{2}){0,2}(?!\d)")
# Heading / chapter / code vocabulary in EU languages (lower case, matched as whole words).
TERMS = [
    "heading", "subheading", "chapter", "cn code", "hs code", "taric",
    "position", "unterposition", "kapitel", "kn-code", "zolltarifnummer", "tarifnummer", "warennummer",
    "sous-position", "chapitre", "code nc",
    "voce", "sottovoce", "capitolo",
    "partida", "subpartida", "capítulo",
    "pozycja", "podpozycja", "rozdział", "kod cn",
    "položka", "podpoložka", "kapitola", "kód kn",
    "onderverdeling", "hoofdstuk", "gn-code",
    "nimike", "alanimike", "ryhmä", "cn-koodi",
    "tulltaxenummer", "undernummer", "kn-nummer",
]
TERM_PATTERN = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in TERMS) + r")(?!\w)")
MEASURE_PATTERN = re.compile(r"\(EU\)\s*(?:No\s*)?\d{2,4}/\d+|\(EG\)|\(UE\)|\bC-\d+/\d{2}\b|\d{4}/\d+", re.I)


def records() -> list[dict]:
    with (RAW / "manifest.csv").open(encoding="utf-8", newline="") as fh:
        files = [r for r in csv.DictReader(fh) if r["sha256"] and r["file"].startswith("daily/")]
    out = []
    for f in sorted(files, key=lambda r: r["publication"]):
        with zipfile.ZipFile(RAW / f["file"]) as z:
            for name in z.namelist():
                for row in csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))):
                    row["_publication"] = f["publication"]
                    out.append(row)
    return out


def code_levels(raw: str) -> dict:
    digits = re.match(r"\d*", raw or "").group(0)
    return {"digits": len(digits), "hs6": digits[:6] if len(digits) >= 6 else "",
            "cn8": digits[:8] if len(digits) >= 8 else "", "taric10": digits[:10] if len(digits) >= 10 else ""}


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"[\d\W_]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def counter_table(c: collections.Counter, head: tuple[str, str], label=None, top=None) -> str:
    lines = [f"| {head[0]} | {head[1]} |", "|---|---|"]
    for k, v in c.most_common(top):
        lines.append(f"| {label(k) if label else k} | {v:,} |")
    return "\n".join(lines)


def issue_year(value: str) -> str:
    """Year of issue; the archive writes DD/MM/YYYY, the daily files YYYY-MM-DD."""
    m = re.search(r"(\d{4})-\d{2}-\d{2}|\d{2}/\d{2}/(\d{4})", value or "")
    return (m.group(1) or m.group(2)) if m else "unknown"


def archive_profile(path: Path, out: Path) -> None:
    years = collections.defaultdict(collections.Counter)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as fh:
                for r in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", newline="")):
                    c = years[issue_year(r.get("DATE_OF _ISSUE"))]
                    c["records"] += 1
                    c["status " + (r["STATUS"] or "blank")] += 1
                    reason = (r["INVALIDATION_REASON"] or "").strip()
                    if reason:
                        c["reason " + reason] += 1
                    c["country " + (r["ISSUING_COUNTRY"] or "")] += 1
                    c["language " + (r["LANGUAGE"] or "")] += 1
    total = collections.Counter()
    for c in years.values():
        total.update(c)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"archive": str(path), "by_year": years, "total": total},
                                                   indent=2, default=dict), encoding="utf-8")
    head = ["Year of issue", "Records", "VALID", "Reason 64", "Reason 64 share", "Reason 62", "Reason 61",
            "FI-issued", "Language fi", "Language sv", "Language en"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for y in sorted(years) + ["all"]:
        c = total if y == "all" else years[y]
        n = c["records"]
        lines.append(f"| {y} | {n:,} | {c['status VALID']:,} | {c['reason 64']:,} | {c['reason 64'] / n:.2%} | "
                     f"{c['reason 62']:,} | {c['reason 61']:,} | {c['country FI']:,} | {c['language fi']:,} | "
                     f"{c['language sv']:,} | {c['language en']:,} |")
    reasons = sorted((k for k in total if k.startswith("reason ")), key=lambda k: -total[k])
    md = ["# EBTI complete archive profile (Stage 4)", "",
          f"Generated by `scripts/profile_ebti.py --archive` from `{path.as_posix()}`. Counts only.", "",
          "Reason 64 = invalidated because of incorrect classification; 62 = CJEU ruling, EU measure or "
          "guidance; 61 = nomenclature code change (DG TAXUD, Administrative Guidance on the BTI Process, "
          "14/03/2024, Annex 4, pp. 56-57). Decisions that simply expire carry no reason.", "",
          *lines, "",
          "## Invalidation reasons, all years", "",
          *[f"- {k.split()[1]} {REASONS.get(k.split()[1], '(not in Annex 4)')}: {total[k]:,}" for k in reasons], ""]
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ebti-profile.md")
    ap.add_argument("--archive", type=Path, help="stream the complete archive instead of the daily files")
    a = ap.parse_args()
    if a.archive:
        archive_profile(a.archive, Path(a.out))
        return
    rows = records()
    latest = {}
    for r in rows:
        latest[r["BTI_REFERENCE"]] = r
    uniq = list(latest.values())
    for r in uniq:
        r.update(code_levels(r["NOMENCLATURE_CODE"]))
        d = r["DESCRIPTION_OF_GOODS"] or ""
        r["_code_in_text"] = bool(CODE_PATTERN.search(d))
        r["_term_in_text"] = bool(TERM_PATTERN.search(d.lower()))
        r["_norm"] = normalise(d)
        r["_issue_month"] = (r.get("DATE_OF _ISSUE") or "")[:7]
    window = (min(r["_publication"] for r in rows)[:10], max(r["_publication"] for r in rows)[:10])
    groups = collections.Counter(r["_norm"] for r in uniq if r["_norm"])
    valid = [r for r in uniq if r["STATUS"] == "VALID"]
    issued_in_window = [r for r in valid if window[0] <= (r.get("DATE_OF _ISSUE") or "")[:10] <= window[1]]
    clean = [r for r in issued_in_window if not r["_code_in_text"] and not r["_term_in_text"] and r["cn8"]]
    seen, pool = set(), []
    for r in clean:
        if r["_norm"] and r["_norm"] not in seen:
            seen.add(r["_norm"])
            pool.append(r)
    inval = [r for r in uniq if r["STATUS"] != "VALID"]
    a2 = {code: [r for r in inval if (r["INVALIDATION_REASON"] or "").strip() == code] for code in ("61", "62")}
    a2_named = {code: sum(bool(MEASURE_PATTERN.search(r["INVALIDATION_JUSTIFICATION"] or "")) for r in v)
                for code, v in a2.items()}
    lengths = [len(r["DESCRIPTION_OF_GOODS"] or "") for r in pool] or [0]

    summary = {
        "window": window, "records": len(rows), "unique_references": len(uniq),
        "status": collections.Counter(r["STATUS"] for r in uniq),
        "invalidation_reason": collections.Counter((r["INVALIDATION_REASON"] or "").strip() for r in inval),
        "language_all": collections.Counter(r["LANGUAGE"] for r in uniq),
        "issuing_country_all": collections.Counter(r["ISSUING_COUNTRY"] for r in uniq),
        "code_digits": collections.Counter(r["digits"] for r in uniq),
        "valid_issued_in_window": len(issued_in_window),
        "flag_code_in_text": sum(r["_code_in_text"] for r in issued_in_window),
        "flag_term_in_text": sum(r["_term_in_text"] for r in issued_in_window),
        "duplicate_groups": sum(1 for v in groups.values() if v > 1),
        "records_in_duplicate_groups": sum(v for v in groups.values() if v > 1),
        "a1_pool": len(pool),
        "a1_pool_language": collections.Counter(r["LANGUAGE"] for r in pool),
        "a1_pool_country": collections.Counter(r["ISSUING_COUNTRY"] for r in pool),
        "a1_pool_chapter": collections.Counter(r["hs6"][:2] for r in pool),
        "a1_pool_issue_month": collections.Counter(r["_issue_month"] for r in pool),
        "a1_pool_distinct_hs6": len({r["hs6"] for r in pool}),
        "a1_pool_distinct_cn8": len({r["cn8"] for r in pool}),
        "a1_pool_description_chars": {"median": statistics.median(lengths), "p10": sorted(lengths)[len(lengths) // 10],
                                      "p90": sorted(lengths)[9 * len(lengths) // 10]},
        "a2_reason_61": len(a2["61"]), "a2_reason_61_measure_named": a2_named["61"],
        "a2_reason_62": len(a2["62"]), "a2_reason_62_measure_named": a2_named["62"],
        "a2_reason_62_with_justification": sum(bool((r["INVALIDATION_JUSTIFICATION"] or "").strip()) for r in a2["62"]),
        "a2_reason_61_end_date": collections.Counter((r["END_DATE_OF_VALIDITY"] or "")[:10] for r in a2["61"]),
        "a2_reason_61_heading": collections.Counter(r["NOMENCLATURE_CODE"][:4] for r in a2["61"]),
        # A flagged code that equals the decision's own heading is a leak of the answer, not a stray number.
        "code_in_text_all": sum(r["_code_in_text"] for r in uniq),
        "code_in_text_own_heading": sum(
            any(re.sub(r"\D", "", m)[:4] == r["NOMENCLATURE_CODE"][:4]
                for m in CODE_PATTERN.findall(r["DESCRIPTION_OF_GOODS"] or "")) for r in uniq),
    }

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=dict), encoding="utf-8")
    nordic = sum(summary["a1_pool_language"].get(k, 0) for k in ("fi", "sv"))
    md = [
        "# EBTI snapshot profile (Stage 4)",
        "",
        f"Generated by `scripts/profile_ebti.py` from `data/raw/ebti/` (publications {window[0]} to {window[1]}). "
        "Counts and codes only; no third-party text is copied.",
        "",
        "## Totals",
        "",
        f"- Records in the daily files: {len(rows):,}; unique BTI references: {len(uniq):,} (latest publication kept).",
        f"- VALID and issued inside the window: {len(issued_in_window):,}.",
        f"- Leakage flags among those: code pattern in the description {summary['flag_code_in_text']:,}; "
        f"heading or chapter term {summary['flag_term_in_text']:,}. Over all unique references, "
        f"{summary['code_in_text_all']:,} descriptions contain a code pattern, and in "
        f"{summary['code_in_text_own_heading']:,} of them it is the decision's own heading.",
        f"- Duplicate description groups (all records): {summary['duplicate_groups']:,}, "
        f"covering {summary['records_in_duplicate_groups']:,} records.",
        f"- **A1 pool** (VALID, issued in the window, no flag, CN8 present, one per duplicate group): "
        f"**{len(pool):,}** records; {summary['a1_pool_distinct_hs6']:,} distinct HS6 and "
        f"{summary['a1_pool_distinct_cn8']:,} distinct CN8 codes; Nordic (fi, sv) {nordic}.",
        f"- Description length in the pool (characters): median {summary['a1_pool_description_chars']['median']:,.0f}, "
        f"10th percentile {summary['a1_pool_description_chars']['p10']:,}, 90th percentile {summary['a1_pool_description_chars']['p90']:,}.",
        "",
        "## Status and invalidation reasons (unique references)",
        "",
        counter_table(summary["status"], ("Status", "References")),
        "",
        counter_table(summary["invalidation_reason"], ("Reason", "References"),
                      label=lambda k: f"{k} {REASONS.get(k, '(not in Annex 4)')}" if k else "(blank)"),
        "",
        "## A2 feasibility (rule change)",
        "",
        f"- Reason 62: {summary['a2_reason_62']} references; justification present in "
        f"{summary['a2_reason_62_with_justification']}; a measure or case named in {summary['a2_reason_62_measure_named']}.",
        f"- Reason 61: {summary['a2_reason_61']} references; a measure named in {summary['a2_reason_61_measure_named']}. "
        "Reason 61 is set automatically when a code expires, so the new code must come from the nomenclature "
        "itself (CN correlation tables), not from the BTI record.",
        "- Reason 61 by end of validity: "
        + ", ".join(f"{k} {v:,}" for k, v in summary["a2_reason_61_end_date"].most_common(5)) + ".",
        "- Reason 61 by heading (top 8): "
        + ", ".join(f"{k} {v:,}" for k, v in summary["a2_reason_61_heading"].most_common(8)) + ".",
        "",
        "## Language (all unique references; A1 pool)",
        "",
        "| Language | All | A1 pool |",
        "|---|---|---|",
        *[f"| {k} | {v:,} | {summary['a1_pool_language'].get(k, 0):,} |"
          for k, v in summary["language_all"].most_common()],
        "",
        "## Issuing country (A1 pool)",
        "",
        counter_table(summary["a1_pool_country"], ("Country", "Records")),
        "",
        "## Month of issue (A1 pool)",
        "",
        counter_table(collections.Counter(dict(sorted(summary["a1_pool_issue_month"].items()))), ("Month", "Records")),
        "",
        "## HS chapter (A1 pool, top 25)",
        "",
        counter_table(summary["a1_pool_chapter"], ("Chapter", "Records"), top=25),
        "",
        "## Code depth (digits before the asterisks, all unique references)",
        "",
        counter_table(summary["code_digits"], ("Digits", "References")),
        "",
    ]
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[6:16]))
    print(f"\nwritten: {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
