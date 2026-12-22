"""Configuration of the Stage 5 runs (ADR 0018, decisions 1-3 and 9).

Keys and ceilings are read from `.env`; the environment overrides the file. A key
is never printed: `Settings.describe` shows only whether it is set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENV_FILE = REPO / ".env"


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """KEY=VALUE lines; blank lines and comments ignored; surrounding quotes removed."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class Arm:
    """One experiment arm: a model served only by its pinned provider."""

    model: str
    provider: str

    @property
    def label(self) -> str:
        return f"{self.model}@{self.provider}"

    @classmethod
    def parse(cls, text: str) -> "Arm":
        model, sep, provider = text.strip().partition("@")
        if not sep or not model or not provider:
            raise ValueError(f"arm {text!r} must be model@provider: an unpinned arm is not allowed (ADR 0018)")
        return cls(model=model, provider=provider)


@dataclass
class Settings:
    openrouter_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    typesafe_key: str = ""
    typesafe_base_url: str = "https://api.typesafe.ai"
    arms: list[Arm] = field(default_factory=list)
    jev_model: str = "typesafe/jev-1.13"
    jev_route: str = "openrouter"  # "openrouter" (Decisions API, OpenRouter key) or "typesafe" (own key)
    budget_usd: float = 0.0
    pilot_budget_usd: float = 0.0

    @classmethod
    def load(cls, path: Path = ENV_FILE) -> "Settings":
        env = {**read_env(path), **{k: v for k, v in os.environ.items() if k.isupper()}}
        arms = [Arm.parse(a) for a in env.get("EXPERIMENT_MODELS", "").split(",") if a.strip()]
        return cls(
            openrouter_key=env.get("OPENROUTER_API_KEY", ""),
            openrouter_base_url=env.get("OPENROUTER_BASE_URL", cls.openrouter_base_url),
            typesafe_key=env.get("TYPESAFE_API_KEY", ""),
            typesafe_base_url=env.get("TYPESAFE_BASE_URL", cls.typesafe_base_url),
            arms=arms,
            jev_model=env.get("JEV_MODEL", cls.jev_model),
            jev_route=env.get("JEV_ROUTE", cls.jev_route),
            budget_usd=float(env.get("LLM_BUDGET_USD", "0") or 0),
            pilot_budget_usd=float(env.get("LLM_PILOT_BUDGET_USD", "0") or 0),
        )

    @staticmethod
    def _is_set(key: str) -> bool:
        return bool(key) and "REPLACE_ME" not in key

    def describe(self) -> str:
        lines = [f"OpenRouter key: {'set' if self._is_set(self.openrouter_key) else 'MISSING'}",
                 f"TypeSafe key: {'set' if self._is_set(self.typesafe_key) else 'MISSING'}",
                 f"ceiling ${self.budget_usd:.2f}; pilot ceiling ${self.pilot_budget_usd:.2f}",
                 f"Jev model: {self.jev_model} via {self.jev_route}"]
        lines += [f"arm: {a.label}" for a in self.arms]
        return "\n".join(lines)
