"""Which prompt, answer schema and scorer each instance variant uses (ADR 0018).

A2 instances use the prompt and schema of the task they change (A8 returns, A3 matching), so that the
A2 conditions differ from the base task only in the context they carry. A2 (b) has a prompt of its own
(A2CN), the A1 prompt plus the nomenclature extract, so that the A1 prompt and its hash stay unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import a1_ebti, a3_match, a4_order, a5_promise, a6_replenish, a7_select, a8_policy


@dataclass(frozen=True)
class Spec:
    prompt: str      # prompts/versions/<prompt>/v1.md
    task: str        # "## Task: <task>" section of that file
    schema: dict
    scorer: str      # scoring.SCORERS key


def spec(archetype: str, variant: str) -> Spec:
    if archetype == "A1":
        return Spec("A1", variant, a1_ebti.SCHEMA, "a1")
    if archetype == "A2":
        if variant.startswith("policy-returns"):
            return Spec("A8", "returns", a8_policy.SCHEMA_RETURNS, "decision")
        if variant.startswith("policy-tolerance"):
            return Spec("A3", "domestic", a3_match.SCHEMA, "a3")
        if variant.startswith("cn-split"):
            return Spec("A2CN", "cn_split", a1_ebti.SCHEMA, "cn_split")
    if archetype == "A3":
        return Spec("A3", variant, a3_match.SCHEMA, "a3")
    if archetype == "A4":
        return Spec("A4", variant, a4_order.SCHEMA_CAPTURE if variant == "capture" else a4_order.SCHEMA_INVOICE,
                    variant)
    if archetype == "A5":
        return Spec("A5", variant, a5_promise.SCHEMA_PROMISE if variant == "promise" else a5_promise.SCHEMA_ALLOCATE,
                    variant)
    if archetype == "A6":
        if variant == "net_requirements":
            return Spec("A6", variant, a6_replenish.SCHEMA_NET, "net")
        return Spec("A6", variant, a6_replenish.SCHEMA_ORDER, "order")
    if archetype == "A7":
        return Spec("A7", variant, a7_select.SCHEMA, "select")
    if archetype == "A8":
        schema = {"returns": a8_policy.SCHEMA_RETURNS, "disposition": a8_policy.SCHEMA_DISPOSITION,
                  "acceptance": a8_policy.SCHEMA_ACCEPTANCE}[variant]
        return Spec("A8", variant, schema, "decision")
    raise KeyError(f"no prompt registered for {archetype}/{variant}")
