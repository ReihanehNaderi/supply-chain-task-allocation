"""Simulator parameters from data/raw/stage8-assumptions.csv (ADR 0021; S01-S41).

Every parameter can be set to its base, low or high value (levels) or to an explicit value (values),
as for the allocation instance (`allocation.data.build_instance`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSUMPTIONS = ROOT / "data" / "raw" / "stage8-assumptions.csv"
LEVELS = ("base", "low", "high")


def read_assumptions() -> dict:
    with open(ASSUMPTIONS, encoding="utf-8") as f:
        return {r["symbol"]: r for r in csv.DictReader(f)}


@dataclass
class SimConfig:
    """All simulator parameters, by their symbols in the assumptions file, plus the switches."""
    p: dict
    provenance: dict = field(default_factory=dict)
    # switches (the simulator specification in online supplement S4)
    physical_at_L: bool = False
    interception: bool = False
    human_D: bool = False
    priority_queue: bool = False
    random_regime: bool = False
    manual_load: bool = False    # load-dependent manual error (ADR 0014 §2; ADR 0022, sensitivity case 13)

    def __getitem__(self, key):
        return self.p[key]

    @property
    def truncate(self) -> bool:
        return bool(round(self.p["orders_truncated"]))

    @property
    def e1_backorders(self) -> bool:
        return bool(round(self.p["e1_backorders"]))


def build_config(levels: dict | None = None, values: dict | None = None, **switches) -> SimConfig:
    levels, values = dict(levels or {}), dict(values or {})
    rows = read_assumptions()
    p, prov = {}, {}
    for sym, r in rows.items():
        lv = levels.get(sym, levels.get("*", "base"))
        if lv not in LEVELS:
            raise ValueError(f"level of {sym!r} must be one of {LEVELS}")
        p[sym] = float(r[lv])
        prov[sym] = f"stage8-assumptions.csv:{r['id']}:{lv}"
    for sym, v in values.items():
        if sym not in p:
            raise ValueError(f"unknown simulator parameter {sym!r}")
        p[sym] = float(v)
        prov[sym] = "value"
    return SimConfig(p=p, provenance=prov, **switches)
