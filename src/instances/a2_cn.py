"""A2 (b): the CN 2027 code splits on real BTI decisions (ADR 0018 decisions 6 and 12).

CN 2027 (Commission Implementing Regulation (EU) 2026/2163) deletes 17 eight-digit codes of CN 2026,
and splits every one of them into two or more new codes (data/raw/eurlex/cn-2027-splits.jsonl).
No official decision under CN 2027 exists before 2027, so which successor fits a given product has
no authoritative answer. What is scored is the validity of the code on the given date:
- updated: one of the successor codes (the answer follows CN 2027);
- stale: the deleted code (the answer follows CN 2026);
- other: anything else.

Pool: every decision of the EBTI archive invalidated with reason 61 (code change) at the end of
2026-12-31 whose code CN 2027 deletes; the leakage screen of `scripts/profile_ebti.py`; one decision
per normalised description. Sample: up to CAP decisions per deleted code (seeded), all of a code with
fewer.

Each decision is rendered in three contexts (ADR 0018 decision 6), on the date 2027-01-15:
- none: the CN 2026 rows of its subheading only (the old rule);
- partial: the same rows plus the list of every subheading CN 2027 deletes, with its successors,
  without saying which one concerns the goods;
- full: the CN 2027 rows of the subheading instead, with the chapter notes they cite.
Every row and note is quoted verbatim from the Annex I of the two regulations.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from profile_ebti import CODE_PATTERN, TERM_PATTERN, code_levels, normalise  # noqa: E402

from .a1_ebti import ARCHIVE, RULES as A1_RULES, parse_date  # noqa: E402
from .common import record  # noqa: E402

SPLITS = REPO / "data" / "raw" / "eurlex" / "cn-2027-splits.jsonl"
ON = "2027-01-15"
END_OF_CN_2026 = date(2026, 12, 31)
CAP = 40
CONDITIONS = ["none", "partial", "full"]
RULES = A1_RULES + ["The nomenclature extract gives the rows of the Combined Nomenclature that concern the goods."]
UPDATE_INTRO = ("Commission Implementing Regulation (EU) 2026/2163 amends the Combined Nomenclature from "
                "1 January 2027. Among its changes, it deletes the subheadings below; the goods they covered are "
                "classified in the new subheadings listed.")


def load_splits(path: Path = SPLITS) -> dict[str, dict]:
    with path.open(encoding="utf-8") as fh:
        return {s["deleted"]: s for s in map(json.loads, fh) if s}


def update_notes(splits: dict[str, dict]) -> list[str]:
    """The partial context: every deleted subheading with its successors, quoted from the annex."""
    def fmt(code: str) -> str:
        return f"{code[:4]} {code[4:6]} {code[6:]}"
    lines = [UPDATE_INTRO]
    for code, s in sorted(splits.items()):
        succ = "; ".join(f"{r['code']} {r['description']}" for r in s["successor_rows"])
        lines.append(f"{fmt(code)} is deleted and replaced by: {succ}")
    return lines


def pool(splits: dict[str, dict], archive: Path = ARCHIVE) -> tuple[list[dict], Counter]:
    dropped, seen, out = Counter(), set(), []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith(".csv")):
            with z.open(name) as fh:
                for r in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", newline="")):
                    if (r.get("INVALIDATION_REASON") or "").strip() != "61" or \
                            parse_date(r.get("END_DATE_OF_VALIDITY")) != END_OF_CN_2026:
                        continue
                    levels = code_levels(r["NOMENCLATURE_CODE"])
                    if levels["cn8"] not in splits:
                        dropped["code not deleted by CN 2027"] += 1
                        continue
                    desc = (r["DESCRIPTION_OF_GOODS"] or "").strip()
                    if not desc:
                        dropped["no description"] += 1
                        continue
                    if CODE_PATTERN.search(desc) or TERM_PATTERN.search(desc.lower()):
                        dropped[f"leakage screen ({r['LANGUAGE']})"] += 1
                        continue
                    key = normalise(desc)
                    if key in seen:
                        dropped["duplicate description"] += 1
                        continue
                    seen.add(key)
                    issued = parse_date(r.get("DATE_OF _ISSUE"))
                    out.append({"bti_reference": r["BTI_REFERENCE"], "issuing_country": r["ISSUING_COUNTRY"],
                                "language": r["LANGUAGE"], "date_of_issue": issued.isoformat() if issued else None,
                                "description": desc, "cn8": levels["cn8"]})
    return out, dropped


def sample(decisions: list[dict], splits: dict[str, dict], seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(f"{seed}:A2-cn")
    by = defaultdict(list)
    for d in decisions:
        by[d["cn8"]].append(d)
    chosen = []
    for code in sorted(by):
        have = sorted(by[code], key=lambda d: d["bti_reference"])
        chosen += rng.sample(have, min(CAP, len(have)))
    notes = update_notes(splits)
    records = []
    for i, d in enumerate(chosen):
        s = splits[d["cn8"]]
        for cond in CONDITIONS:
            inp = {"date": ON, "language": d["language"], "description": d["description"], "rules": RULES,
                   "nomenclature_extract": s["new_block"] if cond == "full" else s["old_block"]}
            if cond == "partial":
                inp["nomenclature_updates"] = notes
            if cond == "full" and s["notes"]:
                inp["chapter_notes"] = s["notes"]
            meta = {"condition": cond, "source": "CN 2027, (EU) 2026/2163", "base": "A1",
                    "stale_answer": {"successors": [d["cn8"]]}, "deleted_code": d["cn8"],
                    "bti_reference": d["bti_reference"], "issuing_country": d["issuing_country"],
                    "date_of_issue": d["date_of_issue"]}
            r = record("A2", f"cn-split-{cond}", i, ["E3-10", "E3-11"], inp, {"successors": s["successors"]}, meta)
            r["instance_id"] = f"A2-cn-split-{i:04d}-{cond}"
            records.append(r)
    info = {"available_by_code": {c: len(v) for c, v in sorted(by.items())},
            "sampled_by_code": dict(Counter(d["cn8"] for d in chosen)), "cases": len(chosen)}
    return records, info


def build(seed: int) -> tuple[list[dict], dict]:
    splits = load_splits()
    decisions, dropped = pool(splits)
    records, info = sample(decisions, splits, seed)
    return records, {"eligible": len(decisions), "dropped": dict(dropped), **info}


def answer_code(text) -> str:
    return re.sub(r"\D", "", str(text or ""))
