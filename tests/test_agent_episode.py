"""M4 agent episodes (ADR 0018): the loop must count completion honestly, with a fake transport."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from instances import a3_match  # noqa: E402
from llm.agent import MAX_TURNS, run_episode  # noqa: E402
from llm.client import OpenRouterClient  # noqa: E402
from llm.config import Arm, Settings  # noqa: E402
from llm.ledger import Ledger  # noqa: E402

ARM = Arm.parse("anthropic/claude-sonnet-5.5@anthropic")


def tool_reply(name, args, cost=0.001):
    return {"model": "anthropic/claude-sonnet-5.5", "provider": "Anthropic",
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": f"c-{name}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 50, "cost": cost}}


class Script:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, url, headers, body):
        self.seen.append(json.loads(json.dumps(body)))  # the body as sent, not as later mutated
        data = self.replies.pop(0)
        return 200, data, ""


def client(tmp_path, transport):
    settings = Settings(openrouter_key="test-key-not-real", arms=[ARM], budget_usd=5)
    return OpenRouterClient(settings, Ledger(tmp_path / "l.sqlite", ceiling_usd=5), run_id="t",
                            prices={ARM.model: (2e-6, 10e-6)}, transport=transport,
                            cache_dir=tmp_path / "c", log_dir=tmp_path / "logs")


def test_completed_episode_reads_tools_and_submits(tmp_path):
    inst = a3_match.generate(3, 1)[0]
    final = {**inst["truth"], "confidence": 0.8}
    t = Script([tool_reply("get_invoice", {}), tool_reply("get_purchase_order", {}),
                tool_reply("submit_answer", final)])
    ep = run_episode(client(tmp_path, t), ARM, inst, "p")
    assert ep["status"] == "completed" and ep["turns"] == 3 and ep["answer"] == final
    assert ep["cost_usd"] == 0.003
    last = t.seen[-1]["messages"]
    assert last[-1]["role"] == "tool" and "invoice_number" in last[3]["content"]  # tool data reached the model


def test_episode_without_submission_is_not_completed(tmp_path):
    inst = a3_match.generate(4, 1)[0]
    t = Script([tool_reply("get_policy", {}) for _ in range(MAX_TURNS)])
    ep = run_episode(client(tmp_path, t), ARM, inst, "p")
    assert ep["status"] == "not_completed" and ep["turns"] == MAX_TURNS and ep["answer"] is None


def test_invalid_submission_is_returned_to_the_agent_not_accepted(tmp_path):
    inst = a3_match.generate(5, 1)[0]
    t = Script([tool_reply("submit_answer", {"decision": "maybe"}),
                tool_reply("submit_answer", {**inst["truth"], "confidence": 0.5})])
    ep = run_episode(client(tmp_path, t), ARM, inst, "p")
    assert ep["status"] == "completed" and ep["turns"] == 2
    assert "invalid answer" in t.seen[1]["messages"][-1]["content"]
