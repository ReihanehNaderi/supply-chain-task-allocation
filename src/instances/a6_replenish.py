"""A6 replenishment quantity (E1-02, E2-04, E3-08) and net requirements (E3-04) (the measurement design in online supplement S3).

`order_up_to`: periodic review; order-up-to level = forecast demand over review period + lead time +
safety stock; order = level - inventory position, rounded up to the pack size and at least the
minimum order quantity. `net_requirements`: one component, weekly plan, bill-of-materials factor,
lot-for-lot rounded up to the pack size, lead-time offset; the answer is the first planned order.
The rules are stated verbatim in the input; exact fractions avoid floating-point ties.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

from .common import TODAY, items, iso, plus_days, record

OUT_RULES = [
    "Daily forecast on day d after today (d = 1, 2, ...) = forecast of week ceil(d / 7) divided by 7.",
    "Demand over the protection interval = sum of the daily forecasts for days 1 to (review period + lead time).",
    "Order-up-to level = demand over the protection interval + safety stock.",
    "Inventory position = on hand + all quantities on order - backorders.",
    "If order-up-to level - inventory position is 0 or less, order 0. Otherwise round it up to a whole multiple "
    "of the pack size; if that is below the minimum order quantity, order the minimum order quantity.",
]
NET_RULES = [
    "Gross requirement of the component in week w = planned production of week w x component quantity per unit.",
    "Projected stock: start from on hand; in each week add the scheduled receipts of that week and subtract the "
    "gross requirement.",
    "In the first week in which projected stock would fall below the safety stock, plan an order arriving that "
    "week for (safety stock - projected stock), rounded up to a whole multiple of the pack size.",
    "Release week of that order = arrival week - lead time in weeks.",
    "Report only this first planned order: its release week and quantity.",
]


def order_up_to_truth(inp: dict) -> dict:
    p = inp["policy"]
    days = p["review_period_days"] + p["lead_time_days"]
    weeks = inp["forecast_per_week"]
    demand = sum(Fraction(weeks[math.ceil(d / 7) - 1]) / 7 for d in range(1, days + 1))
    level = demand + p["safety_stock"]
    position = inp["on_hand"] + sum(o["quantity"] for o in inp["on_order"]) - inp["backorders"]
    raw = level - position
    if raw <= 0:
        q = 0
    else:
        q = math.ceil(raw / p["pack_size"]) * p["pack_size"]
        q = max(q, p["minimum_order_quantity"])
    return {"order_quantity": int(q)}


def net_requirements_truth(inp: dict) -> dict:
    stock = inp["on_hand"]
    receipts = {r["week"]: r["quantity"] for r in inp["scheduled_receipts"]}
    for w, plan in enumerate(inp["production_plan"], start=1):
        stock = stock + receipts.get(w, 0) - plan * inp["component_per_unit"]
        if stock < inp["safety_stock"]:
            q = math.ceil((inp["safety_stock"] - stock) / inp["pack_size"]) * inp["pack_size"]
            return {"release_week": w - inp["lead_time_weeks"], "quantity": int(q)}
    return {"release_week": None, "quantity": 0}


def order_up_to_one(rng: random.Random, index: int, item: dict | None = None, variant: str = "order_up_to",
                    thread_id: str | None = None, step: int | None = None) -> dict:
    item = item or items(rng, 1)[0]
    pack = item["pack_size"]
    review = rng.choice([7, 7, 14])
    lead = rng.choice([3, 5, 10, 21, 35]) if variant == "po_release" else rng.choice([2, 3, 5, 7])
    base = rng.randint(5, 80) * max(1, pack // 5)
    weeks = [base + rng.randint(-base // 3, base // 3) for _ in range(math.ceil((review + lead) / 7) + 1)]
    inp = {"today": iso(TODAY), "item": {k: item[k] for k in ("item", "description", "unit")},
           "policy": {"type": "periodic review, order-up-to", "review_period_days": review, "lead_time_days": lead,
                      "safety_stock": rng.randint(0, 3) * base // 2, "pack_size": pack,
                      "minimum_order_quantity": pack * rng.choice([1, 1, 2, 5])},
           "forecast_per_week": weeks, "on_hand": rng.randint(0, 3 * base),
           "on_order": [{"due": iso(plus_days(TODAY, rng.randint(1, lead + 1))), "quantity": rng.randint(1, 4) * pack}
                        for _ in range(rng.randint(0, 2))],
           "backorders": rng.choice([0, 0, rng.randint(1, base)]), "rules": OUT_RULES}
    tasks = ["E3-08"] if variant == "po_release" else ["E1-02", "E2-04"]
    truth = order_up_to_truth(inp)
    return record("A6", variant, index, tasks, inp, truth, {"orders_zero": truth["order_quantity"] == 0},
                  thread_id, step)


def net_requirements_one(rng: random.Random, index: int, component: dict | None = None,
                         thread_id: str | None = None, step: int | None = None) -> dict:
    while True:
        comp = component or items(rng, 1)[0]
        per_unit = rng.choice([1, 2, 4, 6])
        plan = [rng.choice([0, 50, 100, 150, 200, 250]) for _ in range(8)]
        lead = rng.randint(1, 3)
        inp = {"today": iso(TODAY), "component": {k: comp[k] for k in ("item", "description", "unit")},
               "component_per_unit": per_unit, "production_plan": plan, "on_hand": rng.randint(0, 6) * 100,
               "scheduled_receipts": [{"week": w, "quantity": rng.randint(1, 4) * 100}
                                      for w in sorted(rng.sample(range(1, 5), rng.randint(0, 2)))],
               "safety_stock": rng.choice([0, 50, 100, 200]), "pack_size": comp["pack_size"],
               "lead_time_weeks": lead, "rules": NET_RULES}
        truth = net_requirements_truth(inp)
        if truth["release_week"] is not None and truth["release_week"] >= 1:  # a release in the past is not asked
            return record("A6", "net_requirements", index, ["E3-04"], inp, truth, {"weeks": 8}, thread_id, step)


def generate(seed: int, n: int, variant: str) -> list[dict]:
    rng = random.Random(f"{seed}:A6:{variant}")
    if variant == "net_requirements":
        return [net_requirements_one(rng, i) for i in range(n)]
    return [order_up_to_one(rng, i, variant=variant) for i in range(n)]


SCHEMA_ORDER = {"type": "object", "properties": {"order_quantity": {"type": "integer"}, "confidence": {"type": "number"}},
                "required": ["order_quantity", "confidence"], "additionalProperties": False}
SCHEMA_NET = {"type": "object", "properties": {"release_week": {"type": "integer"}, "quantity": {"type": "integer"},
                                               "confidence": {"type": "number"}},
              "required": ["release_week", "quantity", "confidence"], "additionalProperties": False}
