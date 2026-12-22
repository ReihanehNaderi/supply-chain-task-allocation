"""Client for the Jev arm (TypeSafe AI, ADR 0018 decision 2).

Jev answers typed questions about a *state* (text): Choice (one of named options, with probabilities
and confidence) and Noul (a value in 0-1). Two routes reach the same model with the same request
shape {model, state, questions}:
- `openrouter` (default): POST https://openrouter.ai/api/alpha/decisions with the OpenRouter key and
  the model `typesafe/jev-1.13`; the response carries `usage.cost`;
- `typesafe`: POST https://api.typesafe.ai/v1/systemone with a TypeSafe key and the model
  `jev-1.13.0`; the response carries token counts only, so the cost is computed from the price.
The model is pinned to a versioned ID; aliases (`jev-latest`, `~typesafe/jev-latest`, `jev-preview`)
are refused, because they move when a new release ships. Only input tokens are billed ($0.042 per
million on 2026-10-22).

Ledger, cache, failure classes and the call log follow `client.py`.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .client import CACHE_DIR, LOG_DIR, RETRYABLE_STATUS, USER_AGENT, CallResult, Transport, httpx_transport, sha
from .config import Settings
from .ledger import Ledger

PRICE_PER_INPUT_TOKEN = 0.042 / 1_000_000
OPENROUTER_DECISIONS = "https://openrouter.ai/api/alpha/decisions"


def _version(model: str | None) -> str:
    """'typesafe/jev-1.13', 'jev-1.13' and 'jev-1.13.0' all name version 1.13."""
    m = re.search(r"jev-(\d+)\.(\d+)", model or "")
    return f"{m.group(1)}.{m.group(2)}" if m else (model or "")


class JevClient:
    def __init__(self, settings: Settings, ledger: Ledger, run_id: str | None = None,
                 transport: Transport | None = None, cache_dir: Path = CACHE_DIR, log_dir: Path = LOG_DIR):
        if re.search(r"latest|preview|^~", settings.jev_model) or not re.search(r"jev-\d+\.\d+", settings.jev_model):
            raise ValueError(f"pin a versioned Jev model, not {settings.jev_model!r} (ADR 0018)")
        if settings.jev_route == "openrouter":
            key, self.url = settings.openrouter_key, OPENROUTER_DECISIONS
        else:
            key, self.url = settings.typesafe_key, settings.typesafe_base_url.rstrip("/") + "/v1/systemone"
        if not key or "REPLACE_ME" in key:
            raise RuntimeError(f"no key for the Jev route {settings.jev_route!r} in .env")
        self.key = key
        self.settings = settings
        self.ledger = ledger
        self.run_id = run_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.transport = transport or httpx_transport()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_dir) / f"{self.run_id}-jev.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def ask(self, state: str, questions: dict, *, instance_id: str, prompt_hash: str, repetition: int = 0,
            tags: dict | None = None) -> CallResult:
        body = {"model": self.settings.jev_model, "state": state, "questions": questions}
        key = sha({"jev": body, "instance": instance_id, "repetition": repetition, "prompt_hash": prompt_hash})
        arm = f"{self.settings.jev_model}@{self.settings.jev_route}"
        result = CallResult(run_id=self.run_id, arm=arm, instance_id=instance_id, repetition=repetition,
                            prompt_hash=prompt_hash, request_hash=key, status="pending", tags=tags or {})
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            result = CallResult(**{**cached, "run_id": self.run_id, "cached": True, "tags": tags or {}})
            self._log(result)
            return result
        worst = (len(state) + len(json.dumps(questions))) * PRICE_PER_INPUT_TOKEN  # at most one token per character
        entry = self.ledger.reserve(worst, f"{arm}:{instance_id}")
        cost = 0.0
        try:
            for attempt in (1, 2):
                result.attempts = attempt
                t0 = time.perf_counter()
                try:
                    status, data, text = self.transport(
                        self.url, {"Authorization": f"Bearer {self.key}", "User-Agent": USER_AGENT,
                                   "Content-Type": "application/json"}, body)
                except Exception as exc:
                    status, data, text = 0, None, f"{type(exc).__name__}: {exc}"
                result.latency_s = round(time.perf_counter() - t0, 3)
                usage = (data or {}).get("usage") or {}
                tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                result.prompt_tokens += tokens
                result.completion_tokens += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
                cost += float(usage["cost"]) if usage.get("cost") is not None else tokens * PRICE_PER_INPUT_TOKEN
                self._classify(result, status, data, text, questions)
                transient = result.status == "http_error" and (status == 0 or status in RETRYABLE_STATUS)
                if not transient or attempt == 2:
                    break
        finally:
            result.cost_usd = round(cost, 8)
            if cost > 0:
                self.ledger.settle(entry, cost)
            else:
                self.ledger.release(entry)
        if result.status in {"ok", "schema_invalid"}:  # a model mismatch is a service failure: not cached
            cache_file.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
        self._log(result)
        return result

    def _classify(self, result: CallResult, status: int, data: dict | None, text: str, questions: dict) -> None:
        result.error = None
        if status != 200 or not isinstance(data, dict) or "answers" not in data:
            result.status = "http_error"
            result.error = f"HTTP {status}: {text[:300]}"
            return
        result.model_served = data.get("model")
        result.provider_served = data.get("provider") or "typesafe"
        result.finish_reason = "stop"
        result.content = json.dumps(data["answers"], ensure_ascii=False)
        if result.model_served and _version(result.model_served) != _version(self.settings.jev_model):
            result.status = "model_mismatch"
            result.error = f"served {result.model_served!r}, pinned {self.settings.jev_model!r}"
            return
        answers = data["answers"]
        missing = [q for q in questions if q not in answers]
        bad_choice = [q for q, spec in questions.items() if spec.get("type") == "choice" and q in answers
                      and answers[q].get("choice") not in spec.get("criteria", {})]
        if missing or bad_choice:
            result.status = "schema_invalid"
            result.error = f"missing {missing}, invalid choice {bad_choice}"
            return
        result.status = "ok"
        result.answer = answers

    def _log(self, result: CallResult) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"logged_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 **asdict(result)}, ensure_ascii=False) + "\n")
