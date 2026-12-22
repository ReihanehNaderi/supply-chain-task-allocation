"""Versioned prompts (prompts are versioned under prompts/versions/ and hashed at load).

A prompt file has a `## System` section, one `## Task: <name>` section per variant and a `## User`
template with the placeholders {{TASK}}, {{INPUT_JSON}} and {{SCHEMA_JSON}}. The instance input and
the answer schema are inserted verbatim as indented JSON, so the model sees the data shape itself.
The prompt hash is the SHA-256 of the file bytes; it changes with any edit and is logged per call.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[2] / "prompts" / "versions"
PLACEHOLDERS = ("{{TASK}}", "{{INPUT_JSON}}", "{{SCHEMA_JSON}}")


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    sha256: str
    system: str
    tasks: dict
    user: str

    @property
    def hash(self) -> str:
        return f"{self.name}/{self.version}:{self.sha256[:16]}"

    def messages(self, task: str, inp: dict, schema: dict) -> list[dict]:
        if task not in self.tasks:
            raise KeyError(f"prompt {self.name}/{self.version} has no task {task!r}")
        user = (self.user.replace("{{TASK}}", self.tasks[task])
                .replace("{{INPUT_JSON}}", json.dumps(inp, indent=2, ensure_ascii=False))
                .replace("{{SCHEMA_JSON}}", json.dumps(schema, indent=2)))
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]


@lru_cache(maxsize=None)
def load(name: str, version: str = "v1") -> Prompt:
    path = PROMPTS / name / f"{version}.md"
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    sections = {k.strip(): v.strip() for k, v in sections.items()}
    tasks = {k.split(":", 1)[1].strip(): v for k, v in sections.items() if k.startswith("Task:")}
    user = sections.get("User", "")
    missing = [p for p in PLACEHOLDERS if p not in user]
    if "System" not in sections or not tasks or missing:
        raise ValueError(f"{path}: needs a System section, Task sections and the placeholders {missing or PLACEHOLDERS}")
    return Prompt(name, version, hashlib.sha256(raw).hexdigest(), sections["System"], tasks, user)
