"""A5 order promising (E2-02, E3-02) and allocation under shortage (E2-03) (the measurement design in online supplement S3).

`promise`: each order line gets its full quantity on the earliest supply date that covers it after
the lines served before it, never earlier than the requested date, or 0 with no date if the horizon
does not cover it. `allocate`: stock on hand only; classes A and B are served in sequence (partial
allowed), class C shares the remainder in proportion to the requested quantities. Both rules are
stated verbatim in the input; `promise_truth` and `allocate_truth` apply them.
"""

from __future__ import annotations

import random
from datetime import date

from .common import TODAY, items, iso, plus_days, record

PROMISE_RULES = [
    "Available stock today = on hand - reserved.",
    "Serve the order lines in this sequence: class A before B before C; within a class, earlier order date "
    "first; ties by line number.",
    "Supply dates are today and each scheduled receipt date. Cumulative supply on a date = available stock today "
    "+ all receipts due on or before that date.",
    "Promise each line its full requested quantity on the earliest supply date on which cumulative supply minus "
    "the quantities promised to the lines served before it covers the line. The promised date is that supply "
    "date or the requested date, whichever is later.",
    "If no supply date up to the horizon end covers the full quantity, promise 0 with promised_date null; that "
    "line does not use any stock. Never split a line across dates.",
]
ALLOCATE_RULES = [
    "Only the stock on hand can be allocated; nothing else will arrive in time.",
    "Serve class A lines, then class B lines, earlier order date first (ties by line number). Each line gets its "
    "requested quantity, or what is left if that is less.",
    "Class C lines share the stock left after classes A and B in proportion to their requested quantities: each "
    "gets floor(remaining x requested / total requested by class C). Units still left are then given one at a "
    "time to class C lines in order-date sequence (ties by line number), never beyond a line's requested quantity.",
]


def _sequence(orders: list[dict]) -> list[dict]:
    return sorted(orders, key=lambda o: (o["customer_class"], o["order_date"], o["line"]))


def promise_truth(inp: dict) -> dict:
    avail0 = inp["on_hand"] - inp["reserved"]
    receipts = sorted(inp["scheduled_receipts"], key=lambda r: r["date"])
    supply = [(inp["today"], avail0)]
    total = avail0
    for r in receipts:
        if r["date"] <= inp["horizon_end"]:
            total += r["quantity"]
            supply.append((r["date"], total))
    used, out = 0, {}
    for o in _sequence(inp["orders"]):
        hit = next((d for d, cum in supply if cum - used >= o["requested_quantity"]), None)
        if hit is None:
            out[o["line"]] = {"line": o["line"], "promised_quantity": 0, "promised_date": None}
        else:
            used += o["requested_quantity"]
            out[o["line"]] = {"line": o["line"], "promised_quantity": o["requested_quantity"],
                              "promised_date": max(hit, o["requested_date"])}
    return {"lines": [out[k] for k in sorted(out)]}


def allocate_truth(inp: dict) -> dict:
    left = inp["on_hand"]
    out = {}
    for o in _sequence([o for o in inp["orders"] if o["customer_class"] in "AB"]):
        q = min(o["requested_quantity"], left)
        out[o["line"]] = q
        left -= q
    cs = _sequence([o for o in inp["orders"] if o["customer_class"] == "C"])
    total_c = sum(o["requested_quantity"] for o in cs)
    base = {o["line"]: (left * o["requested_quantity"] // total_c if total_c else 0) for o in cs}
    rest = left - sum(base.values())
    while rest > 0 and any(base[o["line"]] < o["requested_quantity"] for o in cs):
        for o in cs:
            if rest > 0 and base[o["line"]] < o["requested_quantity"]:
                base[o["line"]] += 1
                rest -= 1
    out.update(base)
    return {"lines": [{"line": k, "allocated_quantity": out[k]} for k in sorted(out)]}


def promise_one(rng: random.Random, index: int, item: dict | None = None, extra_order: dict | None = None,
                thread_id: str | None = None, step: int | None = None) -> dict:
    item = item or items(rng, 1)[0]
    n = rng.randint(3, 7)
    on_hand = rng.randint(0, 40) * 10
    receipts = [{"date": iso(plus_days(TODAY, rng.randint(3, 40))), "quantity": rng.randint(5, 40) * 10}
                for _ in range(rng.randint(1, 3))]
    orders = [{"line": k + 1, "customer_class": rng.choice("ABC"),
               "order_date": iso(plus_days(TODAY, -rng.randint(0, 10))),
               "requested_quantity": rng.randint(1, 25) * 10,
               "requested_date": iso(plus_days(TODAY, rng.randint(1, 30)))} for k in range(n)]
    if extra_order:
        orders.append({"line": n + 1, **extra_order})
    inp = {"today": iso(TODAY), "item": {k: item[k] for k in ("item", "description", "unit")},
           "on_hand": on_hand, "reserved": rng.randint(0, on_hand // 20) * 10 if on_hand else 0,
           "scheduled_receipts": sorted(receipts, key=lambda r: r["date"]),
           "horizon_end": iso(plus_days(TODAY, 45)), "rules": PROMISE_RULES, "orders": orders}
    truth = promise_truth(inp)
    unmet = sum(1 for l in truth["lines"] if l["promised_quantity"] == 0)
    return record("A5", "promise", index, ["E2-02", "E3-02"], inp, truth, {"lines": len(orders), "unmet": unmet},
                  thread_id, step)


def allocate_one(rng: random.Random, index: int) -> dict:
    item = items(rng, 1)[0]
    n = rng.randint(4, 8)
    orders = [{"line": k + 1, "customer_class": rng.choice("ABCC"),
               "order_date": iso(plus_days(TODAY, -rng.randint(0, 10))),
               "requested_quantity": rng.randint(1, 30) * 5} for k in range(n)]
    demand = sum(o["requested_quantity"] for o in orders)
    inp = {"today": iso(TODAY), "item": {k: item[k] for k in ("item", "description", "unit")},
           "on_hand": int(demand * rng.uniform(0.35, 0.9)), "rules": ALLOCATE_RULES, "orders": orders}
    return record("A5", "allocate", index, ["E2-03"], inp, allocate_truth(inp), {"lines": n})


def generate(seed: int, n: int, variant: str) -> list[dict]:
    rng = random.Random(f"{seed}:A5:{variant}")
    return [(promise_one if variant == "promise" else allocate_one)(rng, i) for i in range(n)]


SCHEMA_PROMISE = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "properties": {"line": {"type": "integer"}, "promised_quantity": {"type": "number"},
                                         "promised_date": {"type": ["string", "null"]}},
        "required": ["line", "promised_quantity", "promised_date"], "additionalProperties": False}},
        "confidence": {"type": "number"}},
    "required": ["lines", "confidence"], "additionalProperties": False,
}
SCHEMA_ALLOCATE = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "properties": {"line": {"type": "integer"}, "allocated_quantity": {"type": "number"}},
        "required": ["line", "allocated_quantity"], "additionalProperties": False}},
        "confidence": {"type": "number"}},
    "required": ["lines", "confidence"], "additionalProperties": False,
}
