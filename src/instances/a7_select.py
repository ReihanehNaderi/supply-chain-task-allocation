"""A7 selection under stated criteria (the measurement design in online supplement S3).

`supplier` (E3-07): knock-out criteria, then a weighted min-max score; the best score wins.
`prequalify` (E3-06): the knock-out step only. `carrier` (E2-07): the cheapest carrier that arrives
in time with a sufficient on-time record. Instances whose winner is not clear (score margin below
0.02) are re-drawn, so ties never decide the truth.
"""

from __future__ import annotations

import random

from .common import TODAY, iso, plus_days, record

WEIGHTS = {"unit_price": 0.5, "lead_time_days": 0.2, "defect_ppm": 0.2, "on_time_percent": 0.1}
SUPPLIER_RULES = [
    "Knock-out: a candidate fails if it lacks ISO 9001 certification, if its capacity per month is below the "
    "monthly demand, or if its defect rate exceeds the maximum defect rate (ppm).",
    "Score the candidates that pass. For unit price, lead time and defect rate (lower is better): "
    "(max - value) / (max - min) over the passing candidates. For on-time delivery (higher is better): "
    "(value - min) / (max - min). If max equals min, that criterion scores 1 for every candidate.",
    "Total score = 0.5 x price score + 0.2 x lead-time score + 0.2 x defect score + 0.1 x on-time score. "
    "Select the candidate with the highest total score.",
]
PREQUAL_RULES = SUPPLIER_RULES[:1] + ["Report the candidates that fail; selected is null in a prequalification."]
CARRIER_RULES = [
    "A carrier is eligible if ship date + transit days is on or before the required delivery date and its on-time "
    "rate is at least 90 percent.",
    "Select the eligible carrier with the lowest rate. List the carriers that are not eligible as failed_knockout.",
]


def knockouts(inp: dict) -> list[str]:
    req = inp["requirements"]
    return sorted(c["id"] for c in inp["candidates"]
                  if not c["iso_9001"] or c["capacity_per_month"] < req["monthly_demand"]
                  or c["defect_ppm"] > req["max_defect_ppm"])


def scores(inp: dict) -> dict[str, float]:
    failed = set(knockouts(inp))
    passing = [c for c in inp["candidates"] if c["id"] not in failed]
    out = {c["id"]: 0.0 for c in passing}
    if not passing:
        return out
    for crit, w in WEIGHTS.items():
        vals = [c[crit] for c in passing]
        lo, hi = min(vals), max(vals)
        for c in passing:
            if hi == lo:
                s = 1.0
            elif crit == "on_time_percent":
                s = (c[crit] - lo) / (hi - lo)
            else:
                s = (hi - c[crit]) / (hi - lo)
            out[c["id"]] += w * s
    return out


def supplier_truth(inp: dict) -> dict:
    sc = scores(inp)
    best = max(sc, key=sc.get) if sc else None
    return {"selected": best, "failed_knockout": knockouts(inp)}


def carrier_truth(inp: dict) -> dict:
    s = inp["shipment"]
    from datetime import date
    ship, need = date.fromisoformat(s["ship_date"]), date.fromisoformat(s["required_delivery_date"])
    eligible = [c for c in inp["carriers"]
                if plus_days(ship, c["transit_days"]) <= need and c["on_time_percent"] >= 90]
    best = min(eligible, key=lambda c: c["rate_eur"])["id"] if eligible else None
    return {"selected": best, "failed_knockout": sorted(c["id"] for c in inp["carriers"] if c not in eligible)}


def _candidates(rng: random.Random, k: int, demand: int) -> list[dict]:
    return [{"id": f"SUP-{j + 1:02d}", "country": rng.choice(["CN", "VN", "IN", "TR", "US", "MX", "TW"]),
             "unit_price": round(rng.uniform(2.0, 9.0), 2), "lead_time_days": rng.randint(14, 70),
             "defect_ppm": rng.choice([50, 120, 250, 400, 800, 1500]), "on_time_percent": rng.randint(78, 99),
             "iso_9001": rng.random() > 0.2, "capacity_per_month": rng.choice([demand // 2, demand, 2 * demand, 4 * demand])}
            for j in range(k)]


def supplier_one(rng: random.Random, index: int, variant: str = "supplier", component: dict | None = None,
                 thread_id: str | None = None, step: int | None = None) -> dict:
    while True:
        demand = rng.choice([2000, 5000, 10000, 20000])
        req = {"monthly_demand": demand, "max_defect_ppm": rng.choice([300, 500, 1000])}
        inp = {"today": iso(TODAY), "rules": PREQUAL_RULES if variant == "prequalify" else SUPPLIER_RULES,
               "component": component and {k: component[k] for k in ("item", "description")},
               "requirements": req, "candidates": _candidates(rng, rng.randint(4, 7), demand)}
        if inp["component"] is None:
            del inp["component"]
        sc = scores(inp)
        if variant == "prequalify":
            if 0 < len(knockouts(inp)) < len(inp["candidates"]):
                truth = {"selected": None, "failed_knockout": knockouts(inp)}
                return record("A7", variant, index, ["E3-06"], inp, truth, {"candidates": len(inp["candidates"])})
            continue
        ranked = sorted(sc.values(), reverse=True)
        if len(ranked) >= 2 and ranked[0] - ranked[1] >= 0.02:
            truth = supplier_truth(inp)
            return record("A7", variant, index, ["E3-07"], inp, truth,
                          {"candidates": len(inp["candidates"]), "margin": round(ranked[0] - ranked[1], 3),
                           "best_raw_price_fails": _cheapest_fails(inp)}, thread_id, step)


def _cheapest_fails(inp: dict) -> bool:
    cheapest = min(inp["candidates"], key=lambda c: c["unit_price"])["id"]
    return cheapest in knockouts(inp)


def carrier_one(rng: random.Random, index: int) -> dict:
    while True:
        ship = plus_days(TODAY, rng.randint(0, 3))
        need = plus_days(ship, rng.randint(2, 7))
        carriers = [{"id": f"CAR-{j + 1:02d}", "rate_eur": round(rng.uniform(80, 400), 2),
                     "transit_days": rng.randint(1, 8), "on_time_percent": rng.randint(82, 99)}
                    for j in range(rng.randint(3, 6))]
        inp = {"today": iso(TODAY), "rules": CARRIER_RULES,
               "shipment": {"ship_date": iso(ship), "required_delivery_date": iso(need),
                            "weight_kg": rng.randint(50, 1500)}, "carriers": carriers}
        truth = carrier_truth(inp)
        if truth["selected"] and len({c["rate_eur"] for c in carriers}) == len(carriers):
            return record("A7", "carrier", index, ["E2-07"], inp, truth, {"carriers": len(carriers)})


def generate(seed: int, n: int, variant: str) -> list[dict]:
    rng = random.Random(f"{seed}:A7:{variant}")
    if variant == "carrier":
        return [carrier_one(rng, i) for i in range(n)]
    return [supplier_one(rng, i, variant) for i in range(n)]


SCHEMA = {"type": "object", "properties": {"selected": {"type": ["string", "null"]},
                                           "failed_knockout": {"type": "array", "items": {"type": "string"}},
                                           "confidence": {"type": "number"}},
          "required": ["selected", "failed_knockout", "confidence"], "additionalProperties": False}
