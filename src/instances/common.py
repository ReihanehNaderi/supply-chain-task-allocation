"""Shared helpers for the instance generators: seeded randomness, money rounding, a synthetic item
master and dates. Rounding is half-up to cents, the rule every prompt states."""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

TODAY = date(2027, 3, 1)  # fixed "today" of every synthetic instance; stated in each input

ITEM_STEMS = [
    ("hex bolt M8x40, zinc plated", "EA", 100), ("hex nut M8, zinc plated", "EA", 200),
    ("flat washer 8 mm", "EA", 500), ("ball bearing 6204-2RS", "EA", 10), ("V-belt A42", "EA", 5),
    ("hydraulic hose 1/2 in, 2 m", "EA", 4), ("pressure gauge 0-10 bar", "EA", 1),
    ("cable tie 300 mm, black", "EA", 100), ("safety gloves, size 9", "PR", 12),
    ("industrial adhesive 310 ml", "EA", 12), ("copper pipe 15 mm, 3 m", "EA", 10),
    ("PVC elbow 90 deg, 32 mm", "EA", 25), ("LED panel 60x60, 36 W", "EA", 4),
    ("circuit breaker C16", "EA", 12), ("terminal block 4 mm2", "EA", 50),
    ("printer paper A4, 80 g", "BOX", 5), ("pallet wrap film 500 mm", "ROLL", 6),
    ("cardboard box 400x300x300", "EA", 25), ("lubricant spray 400 ml", "EA", 12),
    ("air filter element F7", "EA", 2), ("drill bit HSS 8 mm", "EA", 10), ("solenoid valve 24 V", "EA", 1),
    ("stainless hinge 100 mm", "EA", 20), ("rubber gasket DN50", "EA", 25), ("thermal paste 20 g", "EA", 10),
]


def rng_for(seed: int, *salt) -> random.Random:
    return random.Random(f"{seed}:" + ":".join(map(str, salt)))


def money(x) -> Decimal:
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def items(rng: random.Random, k: int) -> list[dict]:
    """k distinct items: id, description, unit, pack size and a list price."""
    chosen = rng.sample(ITEM_STEMS, k)
    out = []
    for desc, unit, pack in chosen:
        out.append({"item": f"I{rng.randint(1000, 9999)}", "description": desc, "unit": unit, "pack_size": pack,
                    "list_price": float(money(rng.uniform(0.05, 80.0) if pack > 1 else rng.uniform(5, 400)))})
    ids = {i["item"] for i in out}
    if len(ids) < k:  # extremely rare id clash: re-draw deterministically
        return items(rng, k)
    return out


def iso(d: date) -> str:
    return d.isoformat()


def plus_days(d: date, n: int) -> date:
    return d + timedelta(days=n)


def record(archetype: str, variant: str, index: int, tasks: list[str], inp: dict, truth: dict,
           meta: dict | None = None, thread_id: str | None = None, step: int | None = None) -> dict:
    return {"instance_id": f"{archetype}-{variant}-{index:04d}", "archetype": archetype, "variant": variant,
            "tasks": tasks, "thread_id": thread_id, "step": step, "input": inp, "truth": truth, "meta": meta or {}}


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
