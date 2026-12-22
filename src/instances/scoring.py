"""Scoring of one answer against the truth of its instance (ADR 0018 decision 8).

Every scorer returns {"correct": bool, ...details}. An answer is correct only if every field the task
asks for is right: partial credit is reported in the details, never in `correct`. A call whose status
is not "ok" (empty, truncated, refusal, schema-invalid, provider mismatch, HTTP error) is a failure;
`score_call` counts it as an error and keeps its failure class, so failures are never dropped.
For A2 the answer is also compared with the stale (old-rule) answer.
"""

from __future__ import annotations

import re

TOL = 0.005  # money: half a cent


def _num_eq(a, b, tol: float = 1e-9) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def a1(answer: dict, truth: dict) -> dict:
    code = re.sub(r"\D", "", str(answer.get("cn8", "")))
    malformed = len(code) != 8
    return {"correct": code == truth["cn8"], "hs6_correct": code[:6] == truth["hs6"],
            "chapter_correct": code[:2] == truth["hs6"][:2], "malformed": malformed}


def cn_split(answer: dict, truth: dict) -> dict:
    """A2 (b): correct if the code is one of the successors the truth lists (code validity on the date;
    ADR 0018 decision 12). The stale answer lists the deleted code, so the same scorer gives `stale`."""
    code = re.sub(r"\D", "", str(answer.get("cn8", "")))
    return {"correct": code in truth["successors"], "malformed": len(code) != 8}


def a3(answer: dict, truth: dict) -> dict:
    decision = answer.get("decision") == truth["decision"]
    found = sorted(set(answer.get("discrepancies") or []))
    return {"correct": decision and found == truth["discrepancies"], "decision_correct": decision}


def capture(answer: dict, truth: dict) -> dict:
    head = all(str(answer.get(k)) == str(truth[k]) for k in ("customer_id", "ship_to", "requested_date"))
    got = sorted((str(l.get("item")), float(l.get("quantity", -1)), str(l.get("unit"))) for l in answer.get("lines") or [])
    want = sorted((l["item"], float(l["quantity"]), l["unit"]) for l in truth["lines"])
    return {"correct": head and got == want, "header_correct": head, "lines_correct": got == want}


def invoice(answer: dict, truth: dict) -> dict:
    totals = all(_num_eq(answer.get(k), truth[k], TOL) for k in
                 ("gross_amount", "discount_amount", "net_amount", "vat_amount", "total"))
    due = answer.get("due_date") == truth["due_date"]
    got = {str(l.get("item")): l for l in answer.get("lines") or []}
    lines = len(got) == len(truth["lines"]) and all(
        l["item"] in got and _num_eq(got[l["item"]].get("quantity"), l["quantity"])
        and _num_eq(got[l["item"]].get("unit_price"), l["unit_price"], TOL)
        and _num_eq(got[l["item"]].get("line_amount"), l["line_amount"], TOL) for l in truth["lines"])
    return {"correct": totals and due and lines, "totals_correct": totals, "lines_correct": lines}


def promise(answer: dict, truth: dict) -> dict:
    got = {l.get("line"): l for l in answer.get("lines") or []}
    ok = len(got) == len(truth["lines"]) and all(
        l["line"] in got and _num_eq(got[l["line"]].get("promised_quantity"), l["promised_quantity"])
        and got[l["line"]].get("promised_date") == l["promised_date"] for l in truth["lines"])
    right = sum(1 for l in truth["lines"] if l["line"] in got
                and _num_eq(got[l["line"]].get("promised_quantity"), l["promised_quantity"])
                and got[l["line"]].get("promised_date") == l["promised_date"])
    return {"correct": ok, "lines_right": right, "lines": len(truth["lines"])}


def allocate(answer: dict, truth: dict) -> dict:
    got = {l.get("line"): l.get("allocated_quantity") for l in answer.get("lines") or []}
    ok = len(got) == len(truth["lines"]) and all(_num_eq(got.get(l["line"]), l["allocated_quantity"])
                                                 for l in truth["lines"])
    return {"correct": ok}


def order(answer: dict, truth: dict) -> dict:
    return {"correct": _num_eq(answer.get("order_quantity"), truth["order_quantity"])}


def net(answer: dict, truth: dict) -> dict:
    week = _num_eq(answer.get("release_week"), truth["release_week"])
    qty = _num_eq(answer.get("quantity"), truth["quantity"])
    return {"correct": week and qty, "week_correct": week, "quantity_correct": qty}


def select(answer: dict, truth: dict) -> dict:
    chosen = answer.get("selected") == truth["selected"]
    failed = sorted(set(answer.get("failed_knockout") or [])) == truth["failed_knockout"]
    return {"correct": chosen and failed, "selected_correct": chosen, "knockouts_correct": failed}


def decision(answer: dict, truth: dict) -> dict:
    d = answer.get("decision") == truth["decision"]
    return {"correct": d and answer.get("reason") == truth["reason"], "decision_correct": d}


SCORERS = {"a1": a1, "cn_split": cn_split, "a3": a3, "capture": capture, "invoice": invoice, "promise": promise, "allocate": allocate,
           "order": order, "net": net, "select": select, "decision": decision}


INFRASTRUCTURE = {"http_error", "provider_mismatch", "account_error", "model_mismatch"}


def score_call(call: dict, instance: dict, scorer: str) -> dict:
    """One scored row: the call's identity, failure class, correctness and confidence.

    `infrastructure` marks a failure of the service, not of the model; such a row is replaced by the
    same call made again later, and is never counted as a model error (ADR 0018, decision 8)."""
    row = {"arm": call["arm"], "instance_id": instance["instance_id"], "archetype": instance["archetype"],
           "variant": instance["variant"], "repetition": call.get("repetition", 0),
           "thread_id": instance.get("thread_id"), "step": instance.get("step"), "status": call["status"],
           "failed": call["status"] != "ok", "infrastructure": call["status"] in INFRASTRUCTURE,
           "cost_usd": call.get("cost_usd", 0.0),
           "prompt_tokens": call.get("prompt_tokens", 0), "completion_tokens": call.get("completion_tokens", 0),
           "reasoning_tokens": call.get("reasoning_tokens", 0), "meta": instance.get("meta", {})}
    answer = call.get("answer") if call["status"] == "ok" else None
    if answer is None:
        row.update({"correct": False, "confidence": None})
        return row
    detail = SCORERS[scorer](answer, instance["truth"])
    conf = answer.get("confidence")
    row.update(detail)
    row["confidence"] = float(conf) if isinstance(conf, (int, float)) and 0 <= conf <= 1 else None
    row["confidence_invalid"] = row["confidence"] is None
    if instance["archetype"] == "A2":
        stale = SCORERS[scorer](answer, instance["meta"]["stale_answer"])
        row["stale"] = bool(stale["correct"])
        row["condition"] = instance["meta"]["condition"]
    return row
