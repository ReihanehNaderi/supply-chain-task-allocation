"""A3 three-way match: purchase order, goods receipt and supplier invoice under a written tolerance
policy (the measurement design in online supplement S3). Tasks: E1-03, E1-04, E2-05, E2-06, E3-12, E3-14.

Each instance is built with a seeded case (none, a discrepancy, or two discrepancies) and its truth
is then re-derived from the stated rules by `evaluate`, so a seeding slip cannot produce a wrong
label. Variant `foreign` (E3-14) invoices in USD with an Incoterm; the rules are the same.
"""

from __future__ import annotations

import random
from decimal import Decimal

from .common import TODAY, items, iso, money, plus_days, record

DISCREPANCIES = ["item_not_ordered", "quantity_exceeds_receipt", "price_above_tolerance", "tax_error",
                 "duplicate_invoice"]
POLICY_TEXT = [
    "1. Every invoiced item must appear on the purchase order. Otherwise: item_not_ordered.",
    "2. For each item on the purchase order, the invoiced quantity must not exceed the quantity received. "
    "Otherwise: quantity_exceeds_receipt.",
    "3. The invoiced unit price may exceed the purchase-order unit price by at most {tol} percent. "
    "Above that: price_above_tolerance. A lower price is accepted.",
    "4. The tax amount must equal the net amount times the tax rate, rounded half-up to cents. "
    "A difference of more than 0.01: tax_error.",
    "5. An invoice number that is in the list of paid invoices: duplicate_invoice.",
    "6. Approve the invoice only if there is no discrepancy. Otherwise block it and list every discrepancy found.",
]
CASES = [("none", 0.33), ("price_within_tolerance", 0.14), ("price_above_tolerance", 0.11),
         ("quantity_exceeds_receipt", 0.11), ("item_not_ordered", 0.08), ("duplicate_invoice", 0.08),
         ("tax_error", 0.08), ("two", 0.07)]


def evaluate(inp: dict) -> dict:
    """The rules of POLICY_TEXT applied to an input; the reference truth."""
    tol = Decimal(str(inp["policy"]["price_tolerance_percent"]))
    po = {l["item"]: l for l in inp["purchase_order"]["lines"]}
    received = {l["item"]: l["quantity_received"] for l in inp["goods_receipt"]["lines"]}
    inv = inp["invoice"]
    found = set()
    for line in inv["lines"]:
        if line["item"] not in po:
            found.add("item_not_ordered")
            continue
        if line["quantity"] > received.get(line["item"], 0):
            found.add("quantity_exceeds_receipt")
        limit = Decimal(str(po[line["item"]]["unit_price"])) * (1 + tol / 100)
        if Decimal(str(line["unit_price"])) > limit:
            found.add("price_above_tolerance")
    expected_tax = money(Decimal(str(inv["net_amount"])) * Decimal(str(inv["tax_rate_percent"])) / 100)
    if abs(Decimal(str(inv["tax_amount"])) - expected_tax) > Decimal("0.01"):
        found.add("tax_error")
    if inv["invoice_number"] in inp["paid_invoice_numbers"]:
        found.add("duplicate_invoice")
    return {"decision": "block" if found else "approve", "discrepancies": sorted(found)}


def _pick(rng: random.Random) -> str:
    x, acc = rng.random(), 0.0
    for case, w in CASES:
        acc += w
        if x < acc:
            return case
    return CASES[-1][0]


def one(rng: random.Random, index: int, variant: str = "domestic", case: str | None = None,
        item_overrides: list[dict] | None = None, thread_id: str | None = None, step: int | None = None) -> dict:
    case = case or _pick(rng)
    tol = 2.0
    currency, incoterm = ("USD", rng.choice(["FOB", "CIF", "EXW"])) if variant == "foreign" else ("EUR", None)
    lines_po = item_overrides or items(rng, rng.randint(2, 5))
    po_lines = [{"line": k + 1, "item": it["item"], "description": it["description"],
                 "quantity": it.get("quantity", rng.randint(1, 40) * it["pack_size"]),
                 "unit_price": float(money(it["list_price"] * rng.uniform(0.85, 1.0)))}
                for k, it in enumerate(lines_po)]
    gr_lines = [{"item": l["item"], "quantity_received": l["quantity"]} for l in po_lines]
    inv_lines = [{"item": l["item"], "quantity": l["quantity"], "unit_price": l["unit_price"]} for l in po_lines]
    seeded = [case] if case not in ("two", "none", "price_within_tolerance") else []
    if case == "two":
        seeded = rng.sample(["price_above_tolerance", "quantity_exceeds_receipt", "tax_error", "item_not_ordered"], 2)
    paid = [f"INV-{rng.randint(10000, 99999)}" for _ in range(rng.randint(3, 6))]
    invoice_number = f"INV-{rng.randint(10000, 99999)}"
    while invoice_number in paid:
        invoice_number = f"INV-{rng.randint(10000, 99999)}"
    k = rng.randrange(len(inv_lines))
    if case == "price_within_tolerance":
        base = Decimal(str(inv_lines[k]["unit_price"]))
        up = money(base * Decimal(str(1 + rng.uniform(0.004, 0.018))))
        inv_lines[k]["unit_price"] = float(up if up > base else base)
    if "price_above_tolerance" in seeded:
        inv_lines[k]["unit_price"] = float(money(Decimal(str(inv_lines[k]["unit_price"])) *
                                                 Decimal(str(1 + rng.uniform(0.03, 0.15)))))
    if "quantity_exceeds_receipt" in seeded:
        j = rng.randrange(len(gr_lines))
        short = max(1, gr_lines[j]["quantity_received"] // rng.choice([2, 3, 4]))
        gr_lines[j]["quantity_received"] = gr_lines[j]["quantity_received"] - short
    if "item_not_ordered" in seeded:
        extra = items(rng, 1)[0]
        while extra["item"] in {l["item"] for l in po_lines}:
            extra = items(rng, 1)[0]
        inv_lines.append({"item": extra["item"], "quantity": rng.randint(1, 10) * extra["pack_size"],
                          "unit_price": extra["list_price"]})
    if "duplicate_invoice" in seeded:
        invoice_number = rng.choice(paid)
    for line in inv_lines:
        line["line_amount"] = float(money(Decimal(str(line["unit_price"])) * line["quantity"]))
    net = money(sum(Decimal(str(l["line_amount"])) for l in inv_lines))
    rate = rng.choice([24.0, 25.5, 19.0, 21.0, 20.0]) if variant == "domestic" else 0.0
    tax = money(net * Decimal(str(rate)) / 100)
    if "tax_error" in seeded:
        if rate == 0.0:
            rate = 25.5
        tax = money(net * Decimal(str(rate)) / 100 + Decimal(str(rng.choice([-1, 1]) * rng.uniform(0.5, 9.0))))
    po_number = f"PO-{rng.randint(100000, 999999)}"
    inp = {
        "today": iso(TODAY),
        "policy": {"price_tolerance_percent": tol, "rules": [t.format(tol=tol) for t in POLICY_TEXT]},
        "paid_invoice_numbers": paid,
        "purchase_order": {"po_number": po_number, "supplier": f"S{rng.randint(100, 999)}", "currency": currency,
                           **({"incoterm": incoterm} if incoterm else {}), "lines": po_lines},
        "goods_receipt": {"po_number": po_number, "receipt_date": iso(plus_days(TODAY, -rng.randint(2, 20))),
                          "lines": gr_lines},
        "invoice": {"invoice_number": invoice_number, "po_number": po_number, "currency": currency,
                    "lines": inv_lines, "net_amount": float(net), "tax_rate_percent": rate,
                    "tax_amount": float(tax), "total": float(net + tax)},
    }
    truth = evaluate(inp)
    tasks = ["E3-12", "E3-14"] if variant == "foreign" else ["E1-03", "E1-04", "E2-05", "E2-06"]
    return record("A3", variant, index, tasks, inp, truth, {"seeded_case": case, "lines": len(inv_lines)},
                  thread_id, step)


def generate(seed: int, n: int, variant: str = "domestic") -> list[dict]:
    rng = random.Random(f"{seed}:A3:{variant}")
    return [one(rng, i, variant) for i in range(n)]


SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "block"]},
        "discrepancies": {"type": "array", "items": {"type": "string", "enum": DISCREPANCIES}},
        "confidence": {"type": "number"},
    },
    "required": ["decision", "discrepancies", "confidence"],
    "additionalProperties": False,
}
