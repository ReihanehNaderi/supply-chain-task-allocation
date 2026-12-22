"""OpenRouter client for the three LLM arms of Stage 5 (ADR 0018).

What every call does, in order:
1. looks the call up in the response cache (model, provider, prompt hash, instance, repetition,
   schema, max_tokens); a cached call is logged as cached and never billed again;
2. reserves its worst-case cost in the ledger (prompt size estimate x input price + max_tokens x
   output price); the call is not made if that could pass the ceiling;
3. sends the request pinned to the arm's provider (`provider.only`, no fallbacks, data collection
   denied), with no sampling parameters and a strict JSON schema for the answer;
4. classifies the reply: ok, empty, truncated, refusal, schema_invalid, provider_mismatch or
   http_error. Only transient failures (HTTP 429/5xx, network, empty reply) are retried, once.
   Every failure is counted and logged, never replaced;
5. settles the ledger at the cost the provider reports (`usage.cost`), and appends one JSON line to
   the call log with prompt hash, served model and provider, tokens, cost and latency.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import jsonschema

from .config import Arm, Settings
from .ledger import Ledger

REPO = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO / ".cache" / "llm" / "responses"
LOG_DIR = REPO / "results" / "experiment_logs"
USER_AGENT = "sc-task-allocation/0.1"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
# Failures of the service rather than of the model: the call is made again in a later session and is
# never scored as a model error (ADR 0018, decision 8). Model failures (empty, truncated, refusal,
# schema_invalid) are scored as errors.
INFRASTRUCTURE = {"http_error", "provider_mismatch", "account_error", "model_mismatch"}


class AccountError(RuntimeError):
    """The account cannot pay for the call (HTTP 402): the run stops instead of logging failures."""

# (status, json or None, text) <- (url, headers, body)
Transport = Callable[[str, dict, dict], tuple[int, dict | None, str]]


def httpx_transport(timeout_s: float = 600.0) -> Transport:
    import httpx

    client = httpx.Client(timeout=timeout_s)

    def send(url: str, headers: dict, body: dict) -> tuple[int, dict | None, str]:
        r = client.post(url, headers=headers, json=body)
        try:
            data = r.json()
        except ValueError:
            data = None
        return r.status_code, data, r.text[:2000]

    return send


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def normalise_provider(name: str | None) -> str:
    return re.sub(r"\s+", "-", (name or "").strip().lower())


def parse_json_answer(text: str) -> dict:
    """The answer object; tolerates a Markdown code fence around it."""
    t = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    if fence:
        t = fence.group(1)
    return json.loads(t)


@dataclass
class CallResult:
    run_id: str
    arm: str
    instance_id: str
    repetition: int
    prompt_hash: str
    request_hash: str
    status: str
    model_served: str | None = None
    provider_served: str | None = None
    finish_reason: str | None = None
    content: str | None = None
    answer: dict | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    attempts: int = 0
    cached: bool = False
    error: str | None = None
    tags: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class OpenRouterClient:
    def __init__(self, settings: Settings, ledger: Ledger, run_id: str | None = None,
                 prices: dict[str, tuple[float, float]] | None = None, transport: Transport | None = None,
                 cache_dir: Path = CACHE_DIR, log_dir: Path = LOG_DIR):
        if not settings.openrouter_key or "REPLACE_ME" in settings.openrouter_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in .env")
        self.settings = settings
        self.ledger = ledger
        self.run_id = run_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.prices = prices or {}
        self.transport = transport or httpx_transport()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_dir) / f"{self.run_id}.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.backoff_s = 15.0

    # -- costs -------------------------------------------------------------------------------
    def worst_case(self, arm: Arm, messages: list[dict], max_tokens: int) -> float:
        if arm.model not in self.prices:
            raise KeyError(f"no price for {arm.model}: load prices before calling (fetch_prices)")
        p_in, p_out = self.prices[arm.model]
        est_in = len(json.dumps(messages, ensure_ascii=False)) / 2.5  # generous: about 4 chars per token
        return est_in * p_in + max_tokens * p_out

    # -- one call ----------------------------------------------------------------------------
    def body(self, arm: Arm, messages: list[dict], schema: dict | None, max_tokens: int,
             tools: list[dict] | None = None) -> dict:
        body = {
            "model": arm.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "provider": {"only": [arm.provider], "allow_fallbacks": False, "require_parameters": True,
                         "data_collection": "deny"},
        }
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def complete(self, arm: Arm, messages: list[dict], *, instance_id: str, prompt_hash: str,
                 schema: dict | None = None, repetition: int = 0, max_tokens: int = 16000,
                 tools: list[dict] | None = None, tags: dict | None = None) -> CallResult:
        body = self.body(arm, messages, schema, max_tokens, tools)
        key = sha({"model": arm.model, "provider": arm.provider, "prompt_hash": prompt_hash,
                   "instance": instance_id, "repetition": repetition, "schema": schema,
                   "max_tokens": max_tokens, "messages": messages, "tools": tools})
        result = CallResult(run_id=self.run_id, arm=arm.label, instance_id=instance_id, repetition=repetition,
                            prompt_hash=prompt_hash, request_hash=key, status="pending", tags=tags or {})
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            result = CallResult(**{**cached, "run_id": self.run_id, "cached": True, "tags": tags or {}})
            self._log(result)
            return result

        entry = self.ledger.reserve(self.worst_case(arm, messages, max_tokens), f"{arm.label}:{instance_id}")
        cost = 0.0
        try:
            for attempt in (1, 2):
                result.attempts = attempt
                t0 = time.perf_counter()
                try:
                    status, data, text = self.transport(
                        self.settings.openrouter_base_url.rstrip("/") + "/chat/completions",
                        {"Authorization": f"Bearer {self.settings.openrouter_key}", "User-Agent": USER_AGENT,
                         "Content-Type": "application/json"},
                        body)
                except Exception as exc:  # network failure: transient
                    status, data, text = 0, None, f"{type(exc).__name__}: {exc}"
                result.latency_s = round(time.perf_counter() - t0, 3)
                cost += self._read_usage(result, data)
                self._classify(result, arm, status, data, text, schema)
                if status == 402:
                    result.status = "account_error"
                    self._log(result)
                    raise AccountError(f"{arm.label}:{instance_id}: {result.error}")
                transient = result.status == "http_error" and (status == 0 or status in RETRYABLE_STATUS)
                if not (transient or result.status == "empty") or attempt == 2:
                    break
                if status == 429:
                    time.sleep(self.backoff_s)  # rate or admission limit: wait before the one retry
        finally:
            result.cost_usd = round(cost, 8)
            if cost > 0:
                self.ledger.settle(entry, cost)
            else:
                self.ledger.release(entry)
        # Model outcomes are cached; service failures (provider mismatch, HTTP errors) are not, so that a
        # later run makes the same call again (ADR 0018 decisions 8 and 13).
        if result.status in {"ok", "truncated", "schema_invalid", "refusal", "empty"}:
            cache_file.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
        self._log(result)
        return result

    # -- helpers -----------------------------------------------------------------------------
    @staticmethod
    def _read_usage(result: CallResult, data: dict | None) -> float:
        usage = (data or {}).get("usage") or {}
        result.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        result.completion_tokens += int(usage.get("completion_tokens") or 0)
        result.reasoning_tokens += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        result.cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return float(usage.get("cost") or 0.0)

    @staticmethod
    def _classify(result: CallResult, arm: Arm, status: int, data: dict | None, text: str, schema: dict | None):
        result.error = None
        if status != 200 or not data or "choices" not in data or not data["choices"]:
            result.status = "http_error"
            err = (data or {}).get("error") if isinstance(data, dict) else None
            result.error = f"HTTP {status}: {json.dumps(err)[:300] if err else text[:300]}"
            return
        result.model_served = data.get("model")
        result.provider_served = data.get("provider")
        choice = data["choices"][0]
        message = choice.get("message") or {}
        result.finish_reason = choice.get("finish_reason")
        result.content = message.get("content")
        if normalise_provider(result.provider_served) != normalise_provider(arm.provider):
            result.status = "provider_mismatch"
            result.error = f"served by {result.provider_served!r}, pinned {arm.provider!r}"
            return
        if message.get("refusal") or result.finish_reason == "content_filter":
            result.status = "refusal"
            result.error = str(message.get("refusal") or result.finish_reason)[:300]
            return
        if result.finish_reason == "length":
            result.status = "truncated"
            return
        if message.get("tool_calls"):
            result.status = "ok"
            # The assistant turn is passed back whole on the next turn: some vendors require their
            # reasoning blocks to be returned with the tool results.
            keep = {k: message[k] for k in ("role", "content", "tool_calls", "reasoning_details") if k in message}
            result.answer = {"tool_calls": message["tool_calls"], "message": {"role": "assistant", **keep}}
            return
        if not (result.content or "").strip():
            result.status = "empty"
            return
        if schema is None:
            result.status = "ok"
            return
        try:
            answer = parse_json_answer(result.content)
            jsonschema.validate(answer, schema)
        except (ValueError, jsonschema.ValidationError) as exc:
            result.status = "schema_invalid"
            result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
            return
        result.status = "ok"
        result.answer = answer

    def _log(self, result: CallResult) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"logged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 **asdict(result)}, ensure_ascii=False) + "\n")


def fetch_prices(models: list[str], transport: Callable[[str], dict] | None = None) -> dict[str, tuple[float, float]]:
    """Per-token prices (input, output) from OpenRouter's public model list; no key is sent."""
    if transport is None:
        import httpx

        def transport(url: str) -> dict:
            return httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=60).json()

    listing = {m["id"]: m for m in transport("https://openrouter.ai/api/v1/models")["data"]}
    out = {}
    for model in models:
        p = listing[model]["pricing"]
        out[model] = (float(p["prompt"]), float(p["completion"]))
    return out
