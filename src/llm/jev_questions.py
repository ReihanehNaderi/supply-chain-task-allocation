"""Typed questions for the Jev arm (ADR 0018 decision 2) and the map back to the archetype's answer.

Jev gets the instance input as its *state* (the same JSON the LLM arms see, rules included) and one
question per field of the answer:
- A3 (and A2 tolerance cases): a Choice approve/block, and a Noul per discrepancy type;
- A7: a Choice among the candidates (supplier, carrier) and a Noul per candidate for the knock-out;
- A8 (and A2 returns cases): a Choice for the decision and a Choice for the reason.
The answer is rebuilt in the archetype's schema and scored by the same scorer as every other arm.
Confidence: the LLM arms give one confidence for the whole answer, so Jev's is the lowest certainty
among its questions (a Choice's confidence, or max(p, 1 - p) for a Noul).
"""

from __future__ import annotations

import json

from instances import a3_match, a8_policy

A3_RULE = {d: a3_match.POLICY_TEXT[i] for i, d in enumerate(
    ["item_not_ordered", "quantity_exceeds_receipt", "price_above_tolerance", "tax_error", "duplicate_invoice"])}


def supported(archetype: str, variant: str) -> bool:
    return archetype in ("A3", "A7", "A8") or (archetype == "A2" and variant.startswith("policy-"))


def _noul(instructions: str) -> dict:
    return {"type": "noul", "instructions": instructions,
            "criteria": {"true": "Yes, by the rules in the state.", "false": "No, by the rules in the state."}}


def build(instance: dict) -> tuple[str, dict]:
    inp, arch, var = instance["input"], instance["archetype"], instance["variant"]
    state = json.dumps(inp, indent=2, ensure_ascii=False)
    if arch == "A3" or (arch == "A2" and var.startswith("policy-tolerance")):
        q = {"decision": {"type": "choice", "instructions": "Under the matching policy in the state (including any "
                          "policy updates), should the supplier invoice be approved or blocked?",
                          "criteria": {"approve": "No rule of the policy finds a discrepancy.",
                                       "block": "At least one rule of the policy finds a discrepancy."}}}
        for d in A3_RULE:
            q[f"has_{d}"] = _noul(f"Under the matching policy in the state, is there a {d} discrepancy?")
        return state, q
    if arch == "A7":
        q = {}
        pool = inp.get("candidates") or inp.get("carriers")
        if var != "prequalify":
            q["selected"] = {"type": "choice", "instructions": "Which one is selected under the rules in the state?",
                             "criteria": {c["id"]: f"{c['id']} is selected." for c in pool}}
        for c in pool:
            q[f"fails_{c['id']}"] = _noul(f"Under the rules in the state, does {c['id']} fail (is it knocked out or "
                                          "not eligible)?")
        return state, q
    if arch == "A8" or (arch == "A2" and var.startswith("policy-returns")):
        decisions = inp.get("allowed_decisions") or a8_policy.RETURN_DECISIONS
        reasons = inp["allowed_reasons"]
        return state, {
            "decision": {"type": "choice", "instructions": "What is the decision under the policy in the state "
                         "(including any policy updates)?", "criteria": {d: f"The decision is {d}." for d in decisions}},
            "reason": {"type": "choice", "instructions": "Which reason code does the policy give for that decision?",
                       "criteria": {r: f"The reason is {r}." for r in reasons}}}
    raise ValueError(f"Jev does not run on {arch}/{var}")


def to_answer(instance: dict, answers: dict) -> dict:
    """Rebuild the archetype answer from Jev's typed answers."""
    arch, var = instance["archetype"], instance["variant"]
    certainty = []
    for a in answers.values():
        if a.get("type") == "noul" or "noul" in a:
            p = float(a.get("noul", 0.5))
            certainty.append(max(p, 1 - p))
        elif a.get("confidence") is not None:
            certainty.append(float(a["confidence"]))
    confidence = min(certainty) if certainty else None
    if arch == "A3" or (arch == "A2" and var.startswith("policy-tolerance")):
        found = sorted(d for d in A3_RULE if float(answers[f"has_{d}"].get("noul", 0)) >= 0.5)
        return {"decision": answers["decision"]["choice"], "discrepancies": found, "confidence": confidence}
    if arch == "A7":
        pool = instance["input"].get("candidates") or instance["input"].get("carriers")
        failed = sorted(c["id"] for c in pool if float(answers[f"fails_{c['id']}"].get("noul", 0)) >= 0.5)
        selected = answers["selected"]["choice"] if "selected" in answers else None
        return {"selected": selected, "failed_knockout": failed, "confidence": confidence}
    return {"decision": answers["decision"]["choice"], "reason": answers["reason"]["choice"], "confidence": confidence}
