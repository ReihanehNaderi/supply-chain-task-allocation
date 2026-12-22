"""A4 order capture (A4a) and document generation (A4b) (the measurement design in online supplement S3).

A4a (E2-01, E3-01): a customer e-mail in free text plus extracts of the customer and item masters
-> the order record. Every reference in the e-mail resolves to exactly one master record, dates are
written out in full (no "next Friday"), and pack quantities name the pack ("3 boxes"), so the answer
is determined by the input.

A4b (E2-08, E2-09, E3-09, E3-15, E3-16): a shipment, a price list and contract terms -> the invoice
fields, by the arithmetic the rules state.
"""

from __future__ import annotations

import random
from datetime import date
from decimal import Decimal

from .common import TODAY, items, iso, money, plus_days, record

COMPANIES = [("Nordic Tools Oy", "Nordic Tools"), ("Baltic Machinery AB", "Baltic Machinery"),
             ("Lakeside Hardware Oy", "Lakeside"), ("Saimaa Industrial Ltd", "Saimaa Industrial"),
             ("Karelia Build Oy", "Karelia Build"), ("Helsinki Fasteners Oy", "HFast"),
             ("Aurora Electric AB", "Aurora Electric"), ("Pohjola Supply Oy", "Pohjola Supply"),
             ("Kvarken Logistics Oy", "Kvarken"), ("Bothnia Maintenance AB", "Bothnia Maint.")]
CITIES = ["Lappeenranta", "Lahti", "Kouvola", "Tampere", "Oulu", "Turku", "Espoo", "Vaasa", "Kuopio", "Joensuu"]
PEOPLE = ["Anna Virtanen", "Mikko Korhonen", "Laura Nieminen", "Jussi Mäkinen", "Sara Lindqvist", "Erik Nyström"]
PACK_WORDS = {"EA": "boxes", "PR": "cartons", "BOX": "pallets", "ROLL": "packs"}
DATE_FORMATS = [lambda d: d.strftime("%d %B %Y").lstrip("0"), lambda d: f"{d.day}.{d.month}.{d.year}",
                lambda d: d.isoformat(), lambda d: d.strftime("%B %d, %Y").replace(" 0", " ")]


def short_ref(desc: str) -> str:
    return desc.split(",")[0]


def capture_one(rng: random.Random, index: int, overrides: dict | None = None, thread_id: str | None = None,
                step: int | None = None, variant: str = "email") -> dict:
    overrides = overrides or {}
    companies = rng.sample(COMPANIES, 4)
    master = []
    for name, alias in companies:
        cities = rng.sample(CITIES, rng.choice([1, 2, 2, 3]))
        master.append({"customer_id": f"C{rng.randint(1000, 9999)}", "name": name, "aliases": [alias],
                       "ship_to": [{"ship_to_id": f"ST{rng.randint(100, 999)}", "city": c,
                                    "address": f"{rng.choice(['Teollisuuskatu', 'Satamatie', 'Varastotie', 'Kauppakatu'])} "
                                               f"{rng.randint(1, 60)}, {c}"} for c in cities]})
    catalogue = overrides.get("catalogue") or items(rng, rng.randint(8, 12))
    customer = master[0]
    rng.shuffle(master)
    k = overrides.get("n_lines") or rng.randint(1, 4)
    ordered = overrides.get("ordered") or rng.sample(catalogue, k)
    ship = rng.choice(customer["ship_to"])
    requested = overrides.get("requested_date") or plus_days(TODAY, rng.randint(5, 40))
    person = rng.choice(PEOPLE)
    lines, sentences = [], []
    for it in ordered:
        qty_packs = overrides.get("quantity_packs") or rng.randint(1, 12)
        ref = short_ref(it["description"]) if rng.random() < 0.8 else f"item {it['item']}"
        if it["pack_size"] > 1 and rng.random() < 0.5:
            qty = qty_packs * it["pack_size"]
            sentences.append(f"{qty_packs} {PACK_WORDS[it['unit']]} of {ref}")
        else:
            qty = overrides.get("quantity_units") or rng.randint(1, 60) * (1 if it["pack_size"] == 1 else 5)
            unit_word = {"EA": "pcs", "PR": "pairs", "BOX": "boxes", "ROLL": "rolls"}[it["unit"]]
            sentences.append(f"{qty} {unit_word} of {ref}")
        lines.append({"item": it["item"], "quantity": qty, "unit": it["unit"]})
    date_text = rng.choice(DATE_FORMATS)(requested)
    ship_text = (f"Please deliver to our {ship['city']} site." if len(customer["ship_to"]) > 1
                 else "Delivery to our usual address, please.")
    who = customer["aliases"][0] if rng.random() < 0.6 else customer["name"]
    body = (f"Hello,\n\nwe would like to order the following:\n" + "\n".join(f"- {s}" for s in sentences) +
            f"\n\nWe need the goods by {date_text}. {ship_text}\n\nBest regards,\n{person}\n{who}")
    inp = {
        "today": iso(TODAY),
        "rules": [
            "Identify the customer from the e-mail signature, using the customer master (name or alias).",
            "Quantities in the order record are in the item's unit from the item master. A quantity the e-mail "
            "gives in the item's own unit (pcs for EA, pairs for PR, boxes for BOX, rolls for ROLL) is used as it "
            "is. A quantity in packs (boxes of an EA item, cartons, pallets or packs) is multiplied by the item's "
            "pack size.",
            "Use the ship-to of that customer in the city the e-mail names; if the e-mail names none, the customer "
            "has exactly one ship-to: use it.",
            "The requested date is the date the e-mail gives, written as YYYY-MM-DD. A date written with dots is "
            "day.month.year.",
        ],
        "customer_master": master,
        "item_master": [{k2: it[k2] for k2 in ("item", "description", "unit", "pack_size")} for it in catalogue],
        "email": {"from": f"{person} <{person.split()[0].lower()}@example.com>",
                  "subject": "Order", "body": body},
    }
    truth = {"customer_id": customer["customer_id"], "ship_to": ship["ship_to_id"], "requested_date": iso(requested),
             "lines": sorted(lines, key=lambda l: l["item"])}
    return record("A4", "capture", index, ["E2-01", "E3-01"], inp, truth, {"lines": len(lines)}, thread_id, step)


def invoice_truth(inp: dict) -> dict:
    prices = {p["item"]: Decimal(str(p["unit_price"])) for p in inp["price_list"]}
    t = inp["terms"]
    lines = []
    for l in inp["shipment"]["lines"]:
        amount = money(prices[l["item"]] * l["quantity_shipped"])
        lines.append({"item": l["item"], "quantity": l["quantity_shipped"], "unit_price": float(prices[l["item"]]),
                      "line_amount": float(amount)})
    gross = money(sum(Decimal(str(l["line_amount"])) for l in lines))
    discount = money(gross * Decimal(str(t["discount_percent"])) / 100) if gross >= Decimal(str(t["discount_threshold"])) else money(0)
    net = gross - discount
    vat = money(net * Decimal(str(t["vat_percent"])) / 100)
    ship_date = date.fromisoformat(inp["shipment"]["ship_date"])
    return {"lines": lines, "gross_amount": float(gross), "discount_amount": float(discount),
            "net_amount": float(net), "vat_amount": float(vat), "total": float(net + vat),
            "due_date": iso(plus_days(ship_date, t["payment_days"]))}


def invoice_one(rng: random.Random, index: int) -> dict:
    catalogue = items(rng, rng.randint(4, 8))
    shipped = rng.sample(catalogue, rng.randint(1, min(5, len(catalogue))))
    lines = [{"item": it["item"], "quantity_shipped": rng.randint(1, 30) * it["pack_size"]} for it in shipped]
    price_list = [{"item": it["item"], "unit_price": float(money(it["list_price"]))} for it in catalogue]
    gross_guess = sum(Decimal(str(p["unit_price"])) * l["quantity_shipped"]
                      for l in lines for p in price_list if p["item"] == l["item"])
    threshold = float(money(gross_guess * Decimal(str(rng.choice([0.6, 0.9, 1.1, 1.5])))))
    terms = {"discount_percent": rng.choice([2.0, 3.0, 5.0]), "discount_threshold": threshold,
             "vat_percent": rng.choice([25.5, 24.0, 21.0, 19.0]), "payment_days": rng.choice([14, 30, 45, 60])}
    inp = {
        "today": iso(TODAY),
        "rules": [
            "Line amount = quantity shipped x unit price from the price list, rounded half-up to cents.",
            "Gross amount = sum of the line amounts.",
            "Discount = gross amount x discount percent, rounded half-up to cents, only if the gross amount is at "
            "least the discount threshold; otherwise 0.",
            "Net amount = gross amount - discount. VAT = net amount x VAT percent, rounded half-up to cents.",
            "Total = net amount + VAT. Due date = ship date + payment days.",
        ],
        "shipment": {"shipment_id": f"SH-{rng.randint(10000, 99999)}", "customer_id": f"C{rng.randint(1000, 9999)}",
                     "ship_date": iso(plus_days(TODAY, -rng.randint(0, 5))), "lines": lines},
        "price_list": price_list,
        "terms": terms,
    }
    return record("A4", "invoice", index, ["E2-08", "E2-09", "E3-09", "E3-15", "E3-16"], inp, invoice_truth(inp),
                  {"lines": len(lines), "discount_applies": invoice_truth(inp)["discount_amount"] > 0})


def generate(seed: int, n: int, variant: str) -> list[dict]:
    rng = random.Random(f"{seed}:A4:{variant}")
    if variant == "capture":
        return [capture_one(rng, i) for i in range(n)]
    return [invoice_one(rng, i) for i in range(n)]


LINE = {"type": "object", "properties": {"item": {"type": "string"}, "quantity": {"type": "number"},
                                         "unit": {"type": "string"}},
        "required": ["item", "quantity", "unit"], "additionalProperties": False}
SCHEMA_CAPTURE = {
    "type": "object",
    "properties": {"customer_id": {"type": "string"}, "ship_to": {"type": "string"},
                   "requested_date": {"type": "string"}, "lines": {"type": "array", "items": LINE},
                   "confidence": {"type": "number"}},
    "required": ["customer_id", "ship_to", "requested_date", "lines", "confidence"],
    "additionalProperties": False,
}
INV_LINE = {"type": "object", "properties": {"item": {"type": "string"}, "quantity": {"type": "number"},
                                             "unit_price": {"type": "number"}, "line_amount": {"type": "number"}},
            "required": ["item", "quantity", "unit_price", "line_amount"], "additionalProperties": False}
SCHEMA_INVOICE = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": INV_LINE}, "gross_amount": {"type": "number"},
                   "discount_amount": {"type": "number"}, "net_amount": {"type": "number"},
                   "vat_amount": {"type": "number"}, "total": {"type": "number"}, "due_date": {"type": "string"},
                   "confidence": {"type": "number"}},
    "required": ["lines", "gross_amount", "discount_amount", "net_amount", "vat_amount", "total", "due_date",
                 "confidence"],
    "additionalProperties": False,
}
