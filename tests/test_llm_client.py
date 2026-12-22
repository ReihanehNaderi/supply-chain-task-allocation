"""Stage 5 LLM client (ADR 0018): the safeguards must work before any real call is made.

Every test uses a fake transport, so nothing leaves the machine and nothing is billed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from llm.client import OpenRouterClient  # noqa: E402
from llm.config import Arm, Settings  # noqa: E402
from llm.ledger import BudgetExceeded, Ledger  # noqa: E402
from llm.typesafe import JevClient  # noqa: E402

ARM = Arm.parse("openai/gpt-6-luna@openai")
SCHEMA = {"type": "object", "properties": {"cn8": {"type": "string", "pattern": "^[0-9]{8}$"},
                                           "confidence": {"type": "number"}},
          "required": ["cn8", "confidence"], "additionalProperties": False}
PRICES = {"openai/gpt-6-luna": (0.10e-6, 0.50e-6)}
MESSAGES = [{"role": "user", "content": "Classify: steel screws"}]


def reply(content='{"cn8": "73181595", "confidence": 0.8}', finish="stop", provider="OpenAI", cost=0.0004,
          refusal=None):
    return {"model": "openai/gpt-6-luna", "provider": provider,
            "choices": [{"finish_reason": finish, "message": {"content": content, "refusal": refusal}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 300, "cost": cost,
                      "completion_tokens_details": {"reasoning_tokens": 250}}}


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.bodies = []

    def __call__(self, url, headers, body):
        self.bodies.append(body)
        status, data = self.responses.pop(0)
        return status, data, json.dumps(data)


def make(tmp_path, transport, ceiling=1.0):
    settings = Settings(openrouter_key="test-key-not-real", arms=[ARM], budget_usd=ceiling)
    ledger = Ledger(tmp_path / "ledger.sqlite", ceiling_usd=ceiling)
    client = OpenRouterClient(settings, ledger, run_id="t", prices=PRICES, transport=transport,
                              cache_dir=tmp_path / "cache", log_dir=tmp_path / "logs")
    return client, ledger


def call(client, instance="i1", repetition=0):
    return client.complete(ARM, MESSAGES, instance_id=instance, prompt_hash="p1", schema=SCHEMA,
                           repetition=repetition, max_tokens=16000)


def test_request_is_pinned_and_sets_no_sampling_parameters(tmp_path):
    t = FakeTransport((200, reply()))
    client, _ = make(tmp_path, t)
    assert call(client).ok
    body = t.bodies[0]
    assert body["provider"] == {"only": ["openai"], "allow_fallbacks": False, "require_parameters": True,
                                "data_collection": "deny"}
    assert not {"temperature", "top_p", "top_k", "seed"} & set(body)
    assert body["response_format"]["json_schema"]["strict"] is True


def test_ceiling_blocks_the_call_before_it_is_sent(tmp_path):
    t = FakeTransport((200, reply()))
    client, _ = make(tmp_path, t, ceiling=0.005)  # worst case 16,000 x $0.5/M = $0.008
    with pytest.raises(BudgetExceeded):
        call(client)
    assert t.bodies == []


def test_truncated_empty_refusal_and_schema_failures_are_classified(tmp_path):
    t = FakeTransport((200, reply(finish="length")), (200, reply(content="  ")), (200, reply(content="  ")),
                      (200, reply(refusal="cannot help")), (200, reply(content='{"cn8": "7318"}')))
    client, _ = make(tmp_path, t)
    assert call(client, "a").status == "truncated"
    empty = call(client, "b")
    assert empty.status == "empty" and empty.attempts == 2  # one retry, then counted
    assert call(client, "c").status == "refusal"
    assert call(client, "d").status == "schema_invalid"


def test_other_provider_is_flagged(tmp_path):
    client, _ = make(tmp_path, FakeTransport((200, reply(provider="Azure"))))
    assert call(client).status == "provider_mismatch"


def test_transient_error_is_retried_once_only(tmp_path):
    t = FakeTransport((503, {"error": {"message": "busy"}}), (503, {"error": {"message": "busy"}}))
    client, ledger = make(tmp_path, t)
    r = call(client)
    assert r.status == "http_error" and r.attempts == 2 and len(t.bodies) == 2
    assert ledger.spent() == 0 and ledger.committed() == 0  # nothing billed, reservation released


def test_unpaid_account_stops_the_run_instead_of_logging_errors(tmp_path):
    from llm.client import AccountError
    t = FakeTransport((402, {"error": {"message": "would exceed your available credits"}}))
    client, ledger = make(tmp_path, t)
    with pytest.raises(AccountError):
        call(client)
    assert ledger.committed() == 0  # nothing billed, reservation released


def test_rate_limit_waits_before_the_retry(tmp_path, monkeypatch):
    import llm.client as c
    slept = []
    monkeypatch.setattr(c.time, "sleep", lambda s: slept.append(s))
    t = FakeTransport((429, {"error": {"message": "slow down"}}), (200, reply()))
    client, _ = make(tmp_path, t)
    assert call(client).ok and slept == [client.backoff_s]


def test_cache_prevents_double_billing_and_key_depends_on_provider(tmp_path):
    t = FakeTransport((200, reply(cost=0.0004)), (200, reply(provider="Anthropic", cost=0.002)))
    client, ledger = make(tmp_path, t)
    first = call(client)
    again = call(client)
    assert again.cached and len(t.bodies) == 1
    assert ledger.spent() == pytest.approx(0.0004)
    other = client.complete(Arm.parse("openai/gpt-6-luna@anthropic"), MESSAGES, instance_id="i1",
                            prompt_hash="p1", schema=SCHEMA, max_tokens=16000)
    assert other.request_hash != first.request_hash and len(t.bodies) == 2


def test_a_provider_mismatch_is_not_cached_and_is_sent_again(tmp_path):
    t = FakeTransport((200, reply(provider="Azure")), (200, reply()))
    client, _ = make(tmp_path, t)
    assert call(client).status == "provider_mismatch"
    again = call(client)
    assert again.ok and not again.cached and len(t.bodies) == 2


def test_a_jev_model_mismatch_is_not_cached_and_is_sent_again(tmp_path):
    def answer(model):
        return {"model": model, "provider": "TypeSafe", "usage": {"cost": 0.00001, "prompt_tokens": 100},
                "answers": {"decision": {"type": "choice", "choice": "approve", "confidence": 0.9}}}
    t = FakeTransport((200, answer("typesafe/jev-1.12-20260801")), (200, answer("typesafe/jev-1.13-20260917")))
    settings = Settings(openrouter_key="test-key-not-real", arms=[ARM], budget_usd=1.0,
                        jev_model="typesafe/jev-1.13", jev_route="openrouter")
    jev = JevClient(settings, Ledger(tmp_path / "ledger.sqlite", ceiling_usd=1.0), run_id="t", transport=t,
                    cache_dir=tmp_path / "cache", log_dir=tmp_path / "logs")
    questions = {"decision": {"type": "choice", "choices": ["approve", "block"]}}
    first = jev.ask("state", questions, instance_id="j1", prompt_hash="jev/v1")
    assert first.status == "model_mismatch"
    again = jev.ask("state", questions, instance_id="j1", prompt_hash="jev/v1")
    assert not again.cached and len(t.bodies) == 2


def test_log_costs_add_up_to_the_ledger(tmp_path):
    t = FakeTransport((200, reply(cost=0.0004)), (200, reply(cost=0.0007)))
    client, ledger = make(tmp_path, t)
    call(client, "x")
    call(client, "y")
    logged = [json.loads(line) for line in client.log_path.read_text(encoding="utf-8").splitlines()]
    assert sum(r["cost_usd"] for r in logged if not r["cached"]) == pytest.approx(ledger.spent())


def test_pilot_ceiling_and_total_ceiling_both_hold(tmp_path):
    from llm.ledger import CompositeLedger
    total = Ledger(tmp_path / "ledger.sqlite", ceiling_usd=1.0, scope="stage5")
    pilot = Ledger(tmp_path / "ledger.sqlite", ceiling_usd=0.01, scope="pilot")
    both = CompositeLedger(total, pilot)
    entries = both.reserve(0.008, "a")
    both.settle(entries, 0.006)
    with pytest.raises(BudgetExceeded):
        both.reserve(0.008, "b")  # fits the total, not the pilot
    assert total.committed() == pytest.approx(0.006)  # the refused call left nothing behind


def test_unpinned_arm_is_refused():
    with pytest.raises(ValueError):
        Arm.parse("openai/gpt-6-luna")


QUESTIONS = {"decision": {"type": "choice", "instructions": "Approve or block?",
                          "criteria": {"approve": "matches", "block": "does not match"}}}


def test_jev_refuses_aliases():
    ledger_path = Path(__file__).parent  # never written: the constructor refuses first
    for alias in ("jev-latest", "~typesafe/jev-latest", "jev-preview", "typesafe/jev-router"):
        with pytest.raises(ValueError):
            JevClient(Settings(openrouter_key="test-key-not-real", jev_model=alias), Ledger.__new__(Ledger))
    assert ledger_path.exists()


def test_jev_via_openrouter_uses_the_reported_cost_and_checks_choices(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite", ceiling_usd=1.0)
    good = {"model": "typesafe/jev-1.13", "answers": {"decision": {"type": "choice", "choice": "block",
                                                                   "confidence": 0.9}},
            "usage": {"prompt_tokens": 1000, "completion_tokens": 0, "cost": 0.000042}}
    bad = {**good, "answers": {"decision": {"type": "choice", "choice": "maybe", "confidence": 0.5}}}
    other = {**good, "model": "typesafe/jev-1.14"}
    t = FakeTransport((200, good), (200, bad), (200, other))
    jev = JevClient(Settings(openrouter_key="test-key-not-real", jev_model="typesafe/jev-1.13"), ledger, run_id="t",
                    transport=t, cache_dir=tmp_path / "cache", log_dir=tmp_path / "logs")
    assert jev.url.endswith("/api/alpha/decisions")
    r = jev.ask("PO and invoice ...", QUESTIONS, instance_id="j1", prompt_hash="p")
    assert r.ok and r.cost_usd == pytest.approx(0.000042) and ledger.spent() == pytest.approx(0.000042)
    assert jev.ask("other", QUESTIONS, instance_id="j2", prompt_hash="p").status == "schema_invalid"
    assert jev.ask("third", QUESTIONS, instance_id="j3", prompt_hash="p").status == "model_mismatch"


def test_jev_via_typesafe_computes_the_cost_from_tokens(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite", ceiling_usd=1.0)
    good = {"model": "jev-1.13.0", "answers": {"decision": {"type": "choice", "choice": "block", "confidence": 0.9}},
            "usage": {"input_tokens": 1000, "output_tokens": 5}}
    jev = JevClient(Settings(typesafe_key="test-key-not-real", jev_model="jev-1.13.0", jev_route="typesafe"), ledger,
                    run_id="t", transport=FakeTransport((200, good)), cache_dir=tmp_path / "cache",
                    log_dir=tmp_path / "logs")
    r = jev.ask("PO and invoice ...", QUESTIONS, instance_id="j1", prompt_hash="p")
    assert r.ok and r.cost_usd == pytest.approx(1000 * 0.042e-6)
