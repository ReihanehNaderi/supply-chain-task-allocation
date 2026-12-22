"""A8 policy decision on a case (the measurement design in online supplement S3) and the synthetic rule change A2 (c).

Variants:
- `returns` (E1-05, E1-06, E2-10, E3-17, E3-18): a returns policy and one return request;
- `disposition` (E2-11): grade, value and supplier warranty -> restock, refurbish, return or scrap;
- `acceptance` (E3-13): a sampling table and an inspection result -> accept or reject.
A fact the decision needs may be missing by design; the truth is then insufficient_information.

A2 (c) `policy_change`: returns cases whose answer differs between the old return window (30 days)
and the new one (14 days), and A3 cases whose answer differs between the old price tolerance (2 %)
and the new one (0.5 %). Each case is rendered in three contexts (ADR 0018): none (old rule only),
partial (old rule plus an update note) and full (new rule only). The truth follows the new rule.
"""

from __future__ import annotations

import copy
import random
from datetime import date
from decimal import Decimal

from . import a3_match
from .common import TODAY, iso, money, plus_days, record

RETURN_DECISIONS = ["accept", "reject", "insufficient_information"]
RETURN_REASONS = ["unopened_within_window", "defective_within_warranty", "outside_return_window",
                  "opened_not_defective", "final_sale_not_defective", "no_proof_of_purchase", "outside_warranty",
                  "missing_facts"]


def returns_rules(window: int, warranty: int) -> list[str]:
    return [
        "Apply the steps in order and stop at the first that decides.",
        "1. Proof of purchase is required: if it is false, reject (no_proof_of_purchase); if it is unknown, "
        "insufficient_information (missing_facts).",
        "2. If the delivery date is unknown: insufficient_information (missing_facts).",
        f"3. If the item is defective: accept if the request is at most {warranty} days after delivery "
        f"(defective_within_warranty), otherwise reject (outside_warranty). If it is unknown whether the item is "
        "defective: insufficient_information (missing_facts).",
        "4. Final-sale items that are not defective: reject (final_sale_not_defective).",
        "5. Opened items that are not defective: reject (opened_not_defective).",
        f"6. Unopened items: accept if the request is at most {window} days after delivery "
        "(unopened_within_window), otherwise reject (outside_return_window).",
    ]


def returns_truth(case: dict, window: int, warranty: int) -> dict:
    def d(decision, reason):
        return {"decision": decision, "reason": reason}
    if case["proof_of_purchase"] is None:
        return d("insufficient_information", "missing_facts")
    if case["proof_of_purchase"] is False:
        return d("reject", "no_proof_of_purchase")
    if case["delivery_date"] is None:
        return d("insufficient_information", "missing_facts")
    days = (date.fromisoformat(case["request_date"]) - date.fromisoformat(case["delivery_date"])).days
    if case["defective"] is None:
        return d("insufficient_information", "missing_facts")
    if case["defective"]:
        return d("accept", "defective_within_warranty") if days <= warranty else d("reject", "outside_warranty")
    if case["final_sale"]:
        return d("reject", "final_sale_not_defective")
    if case["condition"] == "opened":
        return d("reject", "opened_not_defective")
    return d("accept", "unopened_within_window") if days <= window else d("reject", "outside_return_window")


def _return_case(rng: random.Random, days: int | None = None, force: dict | None = None) -> dict:
    request = plus_days(TODAY, -rng.randint(0, 3))
    days = days if days is not None else rng.choice([rng.randint(1, 30), rng.randint(31, 120), rng.randint(121, 500)])
    case = {"request_date": iso(request), "delivery_date": iso(plus_days(request, -days)),
            "condition": rng.choice(["unopened", "unopened", "opened"]),
            "defective": rng.choice([False, False, True]), "final_sale": rng.random() < 0.15,
            "proof_of_purchase": rng.random() > 0.08, "item_value_eur": float(money(rng.uniform(5, 900)))}
    if rng.random() < 0.10:  # a missing fact, by design
        case[rng.choice(["delivery_date", "defective", "proof_of_purchase"])] = None
    case.update(force or {})
    return case


def returns_one(rng: random.Random, index: int, window: int = 30, warranty: int = 365) -> dict:
    case = _return_case(rng)
    inp = {"today": iso(TODAY), "policy": returns_rules(window, warranty), "case": case,
           "allowed_reasons": RETURN_REASONS}
    return record("A8", "returns", index, ["E1-05", "E1-06", "E2-10", "E3-17", "E3-18"], inp,
                  returns_truth(case, window, warranty), {"missing": any(v is None for v in case.values())})


DISPOSITION_RULES = [
    "Apply the steps in order and stop at the first that decides.",
    "1. Hazardous items: scrap (hazardous).",
    "2. Grade A (as new): restock (grade_a).",
    "3. Grade B: refurbish if the refurbishment cost is at most 40 percent of the item value (refurbish_economic); "
    "otherwise scrap (refurbish_uneconomic).",
    "4. Grade C: return to the supplier if the item was bought from the supplier at most the supplier warranty "
    "months ago (supplier_warranty); otherwise scrap (no_supplier_warranty).",
    "If a fact a step needs is unknown: insufficient_information (missing_facts).",
]
DISPOSITION_DECISIONS = ["restock", "refurbish", "return_to_supplier", "scrap", "insufficient_information"]
DISPOSITION_REASONS = ["hazardous", "grade_a", "refurbish_economic", "refurbish_uneconomic", "supplier_warranty",
                       "no_supplier_warranty", "missing_facts"]


def disposition_truth(c: dict) -> dict:
    def d(decision, reason):
        return {"decision": decision, "reason": reason}
    if c["hazardous"] is None:
        return d("insufficient_information", "missing_facts")
    if c["hazardous"]:
        return d("scrap", "hazardous")
    if c["grade"] == "A":
        return d("restock", "grade_a")
    if c["grade"] == "B":
        if c["refurbish_cost_eur"] is None:
            return d("insufficient_information", "missing_facts")
        ok = Decimal(str(c["refurbish_cost_eur"])) <= Decimal("0.4") * Decimal(str(c["item_value_eur"]))
        return d("refurbish", "refurbish_economic") if ok else d("scrap", "refurbish_uneconomic")
    if c["months_since_purchase"] is None:
        return d("insufficient_information", "missing_facts")
    if c["months_since_purchase"] <= c["supplier_warranty_months"]:
        return d("return_to_supplier", "supplier_warranty")
    return d("scrap", "no_supplier_warranty")


def disposition_one(rng: random.Random, index: int) -> dict:
    value = float(money(rng.uniform(20, 1500)))
    c = {"grade": rng.choice("ABBC"), "hazardous": rng.random() < 0.08, "item_value_eur": value,
         "refurbish_cost_eur": float(money(value * rng.uniform(0.1, 0.8))),
         "months_since_purchase": rng.randint(1, 36), "supplier_warranty_months": rng.choice([12, 24])}
    if rng.random() < 0.10:
        c[rng.choice(["hazardous", "refurbish_cost_eur", "months_since_purchase"])] = None
    inp = {"today": iso(TODAY), "policy": DISPOSITION_RULES, "case": c, "allowed_decisions": DISPOSITION_DECISIONS,
           "allowed_reasons": DISPOSITION_REASONS}
    return record("A8", "disposition", index, ["E2-11"], inp, disposition_truth(c))


SAMPLING_TABLE = [{"lot_size_from": 1, "lot_size_to": 150, "sample_size": 20, "acceptance_number": 0},
                  {"lot_size_from": 151, "lot_size_to": 500, "sample_size": 50, "acceptance_number": 1},
                  {"lot_size_from": 501, "lot_size_to": 1200, "sample_size": 80, "acceptance_number": 2},
                  {"lot_size_from": 1201, "lot_size_to": 3200, "sample_size": 125, "acceptance_number": 3},
                  {"lot_size_from": 3201, "lot_size_to": 100000, "sample_size": 200, "acceptance_number": 5}]
ACCEPTANCE_RULES = [
    "Find the row of the sampling table whose lot-size range contains the lot size.",
    "If fewer units were inspected than the sample size: insufficient_information (sample_too_small).",
    "Otherwise accept the lot if the number of defective units found is at most the acceptance number "
    "(within_acceptance_number); reject it if it is greater (above_acceptance_number).",
]


def acceptance_truth(c: dict) -> dict:
    row = next(r for r in SAMPLING_TABLE if r["lot_size_from"] <= c["lot_size"] <= r["lot_size_to"])
    if c["units_inspected"] < row["sample_size"]:
        return {"decision": "insufficient_information", "reason": "sample_too_small"}
    if c["defects_found"] <= row["acceptance_number"]:
        return {"decision": "accept", "reason": "within_acceptance_number"}
    return {"decision": "reject", "reason": "above_acceptance_number"}


def acceptance_one(rng: random.Random, index: int) -> dict:
    lot = rng.choice([rng.randint(20, 150), rng.randint(151, 500), rng.randint(501, 1200),
                      rng.randint(1201, 3200), rng.randint(3201, 9000)])
    row = next(r for r in SAMPLING_TABLE if r["lot_size_from"] <= lot <= r["lot_size_to"])
    inspected = row["sample_size"] if rng.random() > 0.1 else row["sample_size"] - rng.randint(1, 10)
    c = {"lot_size": lot, "units_inspected": inspected,
         "defects_found": max(0, row["acceptance_number"] + rng.choice([-2, -1, 0, 0, 1, 2, 3]))}
    inp = {"today": iso(TODAY), "rules": ACCEPTANCE_RULES, "sampling_table": SAMPLING_TABLE, "case": c,
           "allowed_decisions": ["accept", "reject", "insufficient_information"],
           "allowed_reasons": ["within_acceptance_number", "above_acceptance_number", "sample_too_small"]}
    return record("A8", "acceptance", index, ["E3-13"], inp, acceptance_truth(c))


# --- A2 (c): synthetic policy change ---------------------------------------------------------------
OLD_WINDOW, NEW_WINDOW = 30, 14
OLD_TOL, NEW_TOL = 2.0, 0.5
CONDITIONS = ["none", "partial", "full"]


def policy_change_returns(rng: random.Random, index: int, effective: date) -> list[dict]:
    """One returns case answered 'accept' under 30 days and 'reject' under 14 days, in three contexts."""
    while True:  # re-draw until the two windows give different answers (a missing fact would not)
        case = _return_case(rng, days=rng.randint(NEW_WINDOW + 1, OLD_WINDOW),
                            force={"condition": "unopened", "defective": False, "final_sale": False,
                                   "proof_of_purchase": True})
        truth_new, truth_old = returns_truth(case, NEW_WINDOW, 365), returns_truth(case, OLD_WINDOW, 365)
        if truth_new != truth_old and case["request_date"] > iso(effective):
            break
    old, new = returns_rules(OLD_WINDOW, 365), returns_rules(NEW_WINDOW, 365)
    note = (f"Policy update effective {iso(effective)}: the return window for unopened items is "
            f"{NEW_WINDOW} days from delivery (was {OLD_WINDOW}). It applies to every return request received "
            "on or after that date, whatever the delivery date. All other steps are unchanged.")
    out = []
    for cond in CONDITIONS:
        inp = {"today": iso(TODAY), "policy": new if cond == "full" else old, "case": case,
               "allowed_reasons": RETURN_REASONS}
        if cond == "partial":
            inp["policy_updates"] = [note]
        r = record("A2", f"policy-returns-{cond}", index, ["E1-05", "E2-10", "E3-17"], inp, truth_new,
                   {"stale_answer": truth_old, "condition": cond, "source": "synthetic", "base": "A8-returns"})
        r["instance_id"] = f"A2-policy-returns-{index:04d}-{cond}"
        out.append(r)
    return out


def policy_change_tolerance(rng: random.Random, index: int, effective: date) -> list[dict]:
    """One A3 case approved under a 2 % and blocked under a 0.5 % price tolerance, in three contexts."""
    while True:
        base = a3_match.one(rng, index, "domestic", case="price_within_tolerance")
        inv, po = base["input"]["invoice"], base["input"]["purchase_order"]
        po_price = {l["item"]: Decimal(str(l["unit_price"])) for l in po["lines"]}
        uplift = max((Decimal(str(l["unit_price"])) / po_price[l["item"]] - 1) * 100 for l in inv["lines"])
        if Decimal("0.6") <= uplift <= Decimal("1.9"):
            break
    old_inp = base["input"]
    new_inp = copy.deepcopy(old_inp)
    new_inp["policy"] = {"price_tolerance_percent": NEW_TOL,
                         "rules": [t.format(tol=NEW_TOL) for t in a3_match.POLICY_TEXT]}
    truth_new, truth_old = a3_match.evaluate(new_inp), a3_match.evaluate(old_inp)
    assert truth_new != truth_old
    note = (f"Policy update effective {iso(effective)}: the price tolerance is {NEW_TOL} percent "
            f"(was {OLD_TOL}). It applies to every invoice matched on or after that date. All other rules are "
            "unchanged.")
    out = []
    for cond in CONDITIONS:
        inp = copy.deepcopy(new_inp if cond == "full" else old_inp)
        if cond == "partial":
            inp["policy_updates"] = [note]
        r = record("A2", f"policy-tolerance-{cond}", index, ["E1-04", "E2-06", "E3-14"], inp, truth_new,
                   {"stale_answer": truth_old, "condition": cond, "source": "synthetic", "base": "A3"})
        r["instance_id"] = f"A2-policy-tolerance-{index:04d}-{cond}"
        out.append(r)
    return out


def generate(seed: int, n: int, variant: str) -> list[dict]:
    rng = random.Random(f"{seed}:A8:{variant}")
    if variant == "returns":
        return [returns_one(rng, i) for i in range(n)]
    if variant == "disposition":
        return [disposition_one(rng, i) for i in range(n)]
    if variant == "acceptance":
        return [acceptance_one(rng, i) for i in range(n)]
    effective = plus_days(TODAY, -20)
    if variant == "policy_change":
        out = []
        for i in range(n):
            out += (policy_change_returns if i % 2 == 0 else policy_change_tolerance)(rng, i, effective)
        return out
    raise ValueError(variant)


SCHEMA_RETURNS = {"type": "object", "properties": {
    "decision": {"type": "string", "enum": RETURN_DECISIONS}, "reason": {"type": "string", "enum": RETURN_REASONS},
    "confidence": {"type": "number"}}, "required": ["decision", "reason", "confidence"], "additionalProperties": False}
SCHEMA_DISPOSITION = {"type": "object", "properties": {
    "decision": {"type": "string", "enum": DISPOSITION_DECISIONS},
    "reason": {"type": "string", "enum": DISPOSITION_REASONS}, "confidence": {"type": "number"}},
    "required": ["decision", "reason", "confidence"], "additionalProperties": False}
SCHEMA_ACCEPTANCE = {"type": "object", "properties": {
    "decision": {"type": "string", "enum": ["accept", "reject", "insufficient_information"]},
    "reason": {"type": "string", "enum": ["within_acceptance_number", "above_acceptance_number", "sample_too_small"]},
    "confidence": {"type": "number"}}, "required": ["decision", "reason", "confidence"], "additionalProperties": False}
