"""M4 autonomous-agent episodes on the same instances as M2 (ADR 0013 decision 10; ADR 0018 decision 6).

In M2 the workflow hands the model the whole case. In M4 the model is an agent: it gets the task and
a set of read-only tools that return the parts of the case, decides which to call, and finishes by
calling `submit_answer` with an answer in the archetype's schema. An episode ends when the answer is
submitted or after MAX_TURNS model calls.

Measured per episode (ADR 0014, M4): completion (pi), the answer's correctness among completed
episodes (e^A) and the cost relative to the M2 call on the same instance (kappa). An episode that does
not submit a valid answer counts as not completed; it is never replaced.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import jsonschema

from instances import a3_match, a5_promise

MAX_TURNS = 12
SYSTEM = ("You are an autonomous agent inside a supply chain workflow. The case data is not in this message: "
          "use the tools to read what you need. Apply the rules exactly as written. When you are done, call "
          "submit_answer once with your final answer; the field confidence is your probability, between 0 and 1, "
          f"that the answer is exactly right. You may make at most {MAX_TURNS} model turns.")


def _tool(name: str, description: str, parameters: dict | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": parameters or {"type": "object", "properties": {},
                                                                          "additionalProperties": False}}}


@dataclass
class Environment:
    """Read-only views of one instance, plus the submit tool."""

    task: str
    schema: dict
    views: dict  # tool name -> (description, data returned)
    tools: list = field(init=False)

    def __post_init__(self):
        self.tools = [_tool(n, d) for n, (d, _) in self.views.items()]
        self.tools.append(_tool("submit_answer", "Submit the final answer. Call once.", self.schema))

    def run(self, name: str, arguments: str) -> tuple[str, dict | None]:
        if name == "submit_answer":
            try:
                answer = json.loads(arguments or "{}")
                jsonschema.validate(answer, self.schema)
                return "submitted", answer
            except (ValueError, jsonschema.ValidationError) as exc:
                return f"invalid answer: {type(exc).__name__}: {str(exc)[:200]}", None
        if name in self.views:
            return json.dumps(self.views[name][1], ensure_ascii=False), None
        return f"unknown tool {name}", None


def environment(instance: dict) -> Environment:
    inp = instance["input"]
    if instance["archetype"] == "A5" and instance["variant"] == "promise":
        return Environment(
            "Promise a quantity and a date for every open order line of the item by the rules. Use null as the "
            "date of a line promised 0.", a5_promise.SCHEMA_PROMISE,
            {"get_rules": ("The promising rules.", inp["rules"]),
             "get_item": ("Today's date, the item and the planning horizon end.",
                          {"today": inp["today"], "item": inp["item"], "horizon_end": inp["horizon_end"]}),
             "get_stock": ("Stock on hand and stock already reserved.",
                           {"on_hand": inp["on_hand"], "reserved": inp["reserved"]}),
             "get_scheduled_receipts": ("Receipts scheduled for the item.", inp["scheduled_receipts"]),
             "get_open_orders": ("The open order lines of the item.", inp["orders"])})
    if instance["archetype"] == "A3":
        return Environment(
            "Decide whether to approve or block the supplier invoice under the matching policy, and list every "
            "discrepancy you find (an empty list if there is none).", a3_match.SCHEMA,
            {"get_policy": ("The matching policy.", inp["policy"]),
             "get_invoice": ("The supplier invoice.", inp["invoice"]),
             "get_purchase_order": ("The purchase order the invoice refers to.", inp["purchase_order"]),
             "get_goods_receipt": ("The goods receipt for the purchase order.", inp["goods_receipt"]),
             "get_paid_invoices": ("Invoice numbers already paid.", inp["paid_invoice_numbers"])})
    raise ValueError(f"no agent environment for {instance['archetype']}/{instance['variant']}")


def run_episode(client, arm, instance: dict, prompt_hash: str, repetition: int = 0) -> dict:
    env = environment(instance)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Task: {env.task}\nCase: {instance['instance_id']}"}]
    turns, cost, tokens_in, tokens_out, failures = 0, 0.0, 0, 0, []
    answer, status = None, "not_completed"
    while turns < MAX_TURNS:
        turns += 1
        r = client.complete(arm, list(messages), instance_id=f"{instance['instance_id']}#m4#turn{turns:02d}",
                            prompt_hash=prompt_hash, schema=None, repetition=repetition, tools=env.tools,
                            tags={"mode": "M4", "episode": instance["instance_id"], "turn": turns})
        cost += r.cost_usd
        tokens_in += r.prompt_tokens
        tokens_out += r.completion_tokens
        if not r.ok:
            failures.append(r.status)
            status = f"failed_{r.status}"
            break
        if not r.answer or "tool_calls" not in r.answer:
            messages.append({"role": "assistant", "content": r.content or ""})
            messages.append({"role": "user", "content": "Use the tools, then call submit_answer with your final answer."})
            continue
        messages.append(r.answer["message"])
        for call in r.answer["tool_calls"]:
            fn = call.get("function", {})
            text, submitted = env.run(fn.get("name", ""), fn.get("arguments", ""))
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": text})
            if submitted is not None:
                answer, status = submitted, "completed"
        if status == "completed":
            break
    return {"instance_id": instance["instance_id"], "arm": arm.label, "repetition": repetition, "status": status,
            "answer": answer, "turns": turns, "cost_usd": round(cost, 8), "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out, "failures": failures}
