"""A1 customs classification instances from the EU BTI archive (ADR 0017 decision 3; ADR 0018 decisions 5-6).

Pool:
- decisions VALID in the archive copy, with an 8-digit CN code;
- the leakage screen of `scripts/profile_ebti.py` (no code pattern, no heading or chapter term);
- one decision per normalised description.

Strata:
- main set: issued on or after 2026-07-01 (after every arm's training cutoff);
- contamination stratum: issued in 2025 (before every cutoff).

Language allocation of the main set, fixed before sampling:
- fi, sv and en: every available decision up to 80 each;
- de and fr: up to 200 each;
- every other language: an equal share of the slots that remain (water-filling: a language with fewer
  decisions than the share gives its spare slots to the others);
- if the total is still below the target, the de and fr caps rise together.

The contamination stratum copies the main set's language shares. Sampling inside each stratum is
seeded.

The model sees only the description, its language and the date that fixes the nomenclature in force.
"""

from __future__ import annotations

import csv
import io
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

from .common import record  # noqa: E402

ARCHIVE = REPO / "data" / "raw" / "ebti-full" / "EBTI_full_20261022.zip"
POST_CUTOFF = date(2026, 7, 1)
CONTAMINATION_YEAR = 2025
CAPS = {"fi": 80, "sv": 80, "en": 80, "de": 200, "fr": 200}
RULES = [
    "Classify the goods described below in the Combined Nomenclature (CN) of the European Union in force on the "
    "given date.",
    "Give the 8-digit CN code, digits only.",
]


def parse_date(text: str) -> date | None:
    m = re.match(r"(\d{2})/(\d{2})/(\d{4})", text or "") or re.match(r"(\d{4})-(\d{2})-(\d{2})", text or "")
    if not m:
        return None
    a, b, c = m.groups()
    return date(int(c), int(b), int(a)) if "/" in (text or "") else date(int(a), int(b), int(c))


def pool(archive: Path = ARCHIVE) -> tuple[list[dict], Counter]:
    """Eligible decisions of the 2025 and 2026 files, with the counts dropped at each step."""
    dropped, seen, out = Counter(), set(), []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if re.search(r"(2025|2026)\.csv$", n)):
            with z.open(name) as fh:
                for r in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", newline="")):
                    issued = parse_date(r.get("DATE_OF _ISSUE"))
                    if r["STATUS"] != "VALID":
                        dropped["not valid"] += 1
                        continue
                    if issued is None or not (issued.year == CONTAMINATION_YEAR or issued >= POST_CUTOFF):
                        dropped["outside the strata dates"] += 1
                        continue
                    levels = code_levels(r["NOMENCLATURE_CODE"])
                    desc = (r["DESCRIPTION_OF_GOODS"] or "").strip()
                    if not levels["cn8"] or not desc:
                        dropped["no CN8 or no description"] += 1
                        continue
                    if CODE_PATTERN.search(desc) or TERM_PATTERN.search(desc.lower()):
                        dropped[f"leakage screen ({r['LANGUAGE']})"] += 1
                        continue
                    key = normalise(desc)
                    if key in seen:
                        dropped["duplicate description"] += 1
                        continue
                    seen.add(key)
                    out.append({"bti_reference": r["BTI_REFERENCE"], "issuing_country": r["ISSUING_COUNTRY"],
                                "language": r["LANGUAGE"], "date_of_issue": issued.isoformat(),
                                "description": desc, "cn8": levels["cn8"], "hs6": levels["hs6"],
                                "taric10": levels["taric10"],
                                "stratum": "post_cutoff" if issued >= POST_CUTOFF else "contamination"})
    return out, dropped


def allocate(available: Counter, target: int) -> dict[str, int]:
    alloc = {lang: min(available.get(lang, 0), cap) for lang, cap in CAPS.items() if available.get(lang, 0)}
    others = sorted(lang for lang in available if lang not in CAPS)
    remaining = max(0, target - sum(alloc.values()))
    share = 0  # water-filling: the largest equal share that fits, then one more for the first languages
    while sum(min(available[l], share + 1) for l in others) <= remaining and share < max([0] + [available[l] for l in others]):
        share += 1
    for lang in others:
        alloc[lang] = min(available[lang], share)
    for lang in others:
        if sum(alloc.values()) < target and alloc[lang] < available[lang]:
            alloc[lang] += 1
    while sum(alloc.values()) < target:
        grown = False
        for lang in ("de", "fr"):
            if alloc.get(lang, 0) < available.get(lang, 0) and sum(alloc.values()) < target:
                alloc[lang] += 1
                grown = True
        if not grown:
            break
    return alloc


def sample(decisions: list[dict], seed: int, n_main: int = 1000, n_contamination: int = 200) -> tuple[list[dict], dict]:
    rng = random.Random(f"{seed}:A1")
    by = defaultdict(lambda: defaultdict(list))
    for d in decisions:
        by[d["stratum"]][d["language"]].append(d)
    main_avail = Counter({lang: len(v) for lang, v in by["post_cutoff"].items()})
    alloc = allocate(main_avail, n_main)
    chosen = []
    for lang, k in sorted(alloc.items()):
        chosen += rng.sample(sorted(by["post_cutoff"][lang], key=lambda d: d["bti_reference"]), k)
    total = sum(alloc.values())
    cont_alloc = {}
    for lang, k in sorted(alloc.items()):
        want = round(n_contamination * k / total)
        have = sorted(by["contamination"].get(lang, []), key=lambda d: d["bti_reference"])
        cont_alloc[lang] = min(want, len(have))
        chosen += rng.sample(have, cont_alloc[lang])
    records = []
    for i, d in enumerate(chosen):
        inp = {"date": d["date_of_issue"], "language": d["language"], "description": d["description"],
               "rules": RULES}
        truth = {"cn8": d["cn8"], "hs6": d["hs6"], "taric10": d["taric10"]}
        meta = {"stratum": d["stratum"], "bti_reference": d["bti_reference"], "issuing_country": d["issuing_country"],
                "chapter": d["cn8"][:2], "description_chars": len(d["description"])}
        records.append(record("A1", d["stratum"], i, ["E3-10"], inp, truth, meta))
    return records, {"main_available": dict(main_avail), "main_allocation": alloc,
                     "contamination_allocation": cont_alloc}


SCHEMA = {"type": "object", "properties": {"cn8": {"type": "string"}, "confidence": {"type": "number"}},
          "required": ["cn8", "confidence"], "additionalProperties": False}
