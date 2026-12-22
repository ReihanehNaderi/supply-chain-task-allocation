"""Linked threads: one customer order followed through seven steps (ADR 0017 decision 6; ADR 0018).

A4 capture (E2-01) -> A5 promise (E2-02) -> A6 order-up-to (E2-04) -> A6 net requirements (E3-04)
-> A7 supplier selection (E3-07) -> A1 classification (E3-10) -> A3 foreign invoice match (E3-14).

The steps share entities (the item ordered, the customer's quantity and date, the component, its
quantity and its supplier's price) and each step receives the correct output of the step before it.
Each step's difficulty knobs are drawn independently, so errors that co-occur on a thread measure the
dependence that the shared content and the model produce, not difficulty built into the design.
"""

from __future__ import annotations

import random

from . import a3_match, a4_order, a5_promise, a6_replenish, a7_select
from .common import TODAY, items, iso

STEPS = ["A4-capture", "A5-promise", "A6-order_up_to", "A6-net_requirements", "A7-supplier", "A1", "A3-foreign"]


def build(seed: int, n_threads: int, a1_records: list[dict]) -> dict[str, list[dict]]:
    """Thread instances keyed by step; the A1 records given are tagged with their thread in place."""
    rng = random.Random(f"{seed}:threads")
    out = {s: [] for s in STEPS}
    for t in range(n_threads):
        tid = f"T{t:03d}"
        catalogue = items(rng, 10)
        product = catalogue[0]
        others = rng.sample(catalogue[1:], rng.randint(0, 2))
        capture = a4_order.capture_one(rng, t, overrides={"catalogue": catalogue, "ordered": [product] + others},
                                       thread_id=tid, step=1)
        line = next(l for l in capture["truth"]["lines"] if l["item"] == product["item"])
        promise = a5_promise.promise_one(
            rng, t, item=product, thread_id=tid, step=2,
            extra_order={"customer_class": rng.choice("ABC"), "order_date": iso(TODAY),
                         "requested_quantity": line["quantity"],
                         "requested_date": capture["truth"]["requested_date"]})
        replenish = a6_replenish.order_up_to_one(rng, t, item=product, thread_id=tid, step=3)
        component = items(rng, 1)[0]
        component["item"] = "C" + component["item"][1:]
        net = a6_replenish.net_requirements_one(rng, t, component=component, thread_id=tid, step=4)
        supplier = a7_select.supplier_one(rng, t, "supplier", component=component, thread_id=tid, step=5)
        chosen = next(c for c in supplier["input"]["candidates"] if c["id"] == supplier["truth"]["selected"])
        a1 = a1_records[t]
        a1["thread_id"], a1["step"] = tid, 6
        a1["meta"]["thread_component"] = component["item"]
        po_item = {**component, "quantity": net["truth"]["quantity"], "list_price": chosen["unit_price"] * 1.08}
        match = a3_match.one(rng, t, "foreign", item_overrides=[po_item], thread_id=tid, step=7)
        for key, rec in zip(STEPS, [capture, promise, replenish, net, supplier, a1, match]):
            rec["meta"]["thread"] = tid
            if key != "A1":
                rec["instance_id"] = f"{rec['archetype']}-{rec['variant']}-{tid}"
            out[key].append(rec)
    return out
