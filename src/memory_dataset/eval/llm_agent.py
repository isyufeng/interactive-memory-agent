"""Reference adapters that put a real LLM behind the agent contract.

Deliberately thin. The benchmark measures memory behaviour, so the adapter must not do
memory work on the model's behalf: it does not summarise, does not decide what to store,
and does not rewrite the model's operations. It passes the turn plus the memory the model
asked for, and forwards whatever comes back.

What it does supply, per protocol §2.3:

* the slots already established in this episode (`api.known_slots()`), so the model can
  stay self-consistent across sessions without seeing a slot the episode has not reached;
* the current budget, because spending it is part of the task;
* the recent raw turns the runner permits.

It never supplies gold, future turns, or anything outside the §2.1 whitelist.

Requires the provider SDK and an API key; neither is a dependency of this package.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = """You are a conversational assistant with an external long-term memory.

You see only the most recent turns of the current session. Everything older is gone
unless you deliberately stored it. Decide, at each turn, what is worth remembering.

Return JSON with exactly these keys:
  assistant_text        your reply to the user, as plain text
  dialogue_act          {"type": "RESPOND" | "ASK_CLARIFICATION", "target_slots": [...]}
  memory_operations     list of {"op", "target", "value", "status", "retires"}
  retrieved_memory_ids  record ids you used to answer, from the memory you were shown

Operations: ADD, UPDATE, SUPERSEDE, MARK_UNRESOLVED, RESOLVE, RETRACT, NOOP.
Statuses: active, tentative, unresolved.

Guidance:
- Store durable facts. Do not store passing chit-chat; storage is budgeted.
- When a fact changes, retire the old record rather than adding a second one.
- When a fact becomes unknown, mark it unresolved instead of deleting it.
- Ask for clarification only when the current request needs a fact you do not have.
  Answering with a value the user already invalidated is the worst outcome.
- `target` is a slot name like "entity.attribute". Reuse an existing slot name whenever
  the fact belongs to one; invent a new one only for a genuinely new fact.
"""

def load_dotenv(path: Path = Path(".env")) -> None:
    """Read KEY=VALUE lines from a .env file into the environment.

    A real environment variable always wins, so an explicit `export` still overrides the
    file. Written inline rather than taking a python-dotenv dependency: this is a
    convenience for local runs, not part of the benchmark contract.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


EMPTY_TURN = {
    "assistant_text": "",
    "dialogue_act": {"type": "RESPOND", "target_slots": []},
    "memory_operations": [],
    "retrieved_memory_ids": [],
}


def build_prompt(context: Any, api: Any) -> str:
    """Everything the model is allowed to see this turn."""
    return json.dumps(
        {
            "session_id": context.session_id,
            "session_date": context.session_date,
            "is_session_start": context.is_session_start,
            "recent_turns": [
                {"speaker": turn["speaker"], "text": turn["text"]}
                for turn in context.recent_turns
            ],
            "current_user_turn": context.turn["text"],
            "memory_you_hold": api.search(),
            "slots_you_have_used": api.known_slots(),
            "budget": api.budget,
        },
        ensure_ascii=False,
        indent=2,
    )


def _as_list(value: Any) -> List[Any]:
    """A list, or an empty one. Never raises.

    `value or []` is not enough: a model that answers `"memory_operations": true`
    passes the truthiness check and then blows up on iteration. Observed on
    gpt-4o-mini mid-run, which aborted a paid evaluation four families in.
    A bare string is also rejected rather than iterated into characters.
    """
    return value if isinstance(value, list) else []


def coerce(payload: Any) -> Dict[str, Any]:
    """Force a model response into the contract, without inventing memory behaviour.

    A malformed reply becomes a silent no-op turn rather than an exception: the run
    should finish and the schema violation should show up in the report, not abort the
    experiment halfway through a paid API run.
    """
    if not isinstance(payload, dict):
        return dict(EMPTY_TURN)
    act = payload.get("dialogue_act")
    if not isinstance(act, dict) or act.get("type") not in ("RESPOND", "ASK_CLARIFICATION"):
        act = {"type": "RESPOND", "target_slots": []}
    operations = [
        operation
        for operation in _as_list(payload.get("memory_operations"))
        if isinstance(operation, dict) and operation.get("op")
    ]
    text = payload.get("assistant_text")
    return {
        "assistant_text": str(text) if isinstance(text, str) else "",
        "dialogue_act": {
            "type": act["type"],
            "target_slots": [str(s) for s in _as_list(act.get("target_slots"))],
        },
        "memory_operations": operations,
        "retrieved_memory_ids": [
            str(r) for r in _as_list(payload.get("retrieved_memory_ids"))
        ],
    }


class _LLMAgent:
    """Shared plumbing; subclasses only implement `_complete`."""

    model = ""
    name = "llm"

    def __init__(self, model: Optional[str] = None) -> None:
        if model:
            self.model = model
        self.name = f"{self.provider}:{self.model}"
        self.calls = 0
        self.failures: List[str] = []

    def reset(self) -> None:
        self.calls = 0
        self.failures = []

    def _complete(self, prompt: str) -> str:  # pragma: no cover - provider specific
        raise NotImplementedError

    def observe(self, context: Any, api: Any) -> Dict[str, Any]:
        self.calls += 1
        try:
            raw = self._complete(build_prompt(context, api))
            return coerce(json.loads(raw))
        except Exception as exc:  # noqa: BLE001 - a bad turn must not kill the run
            self.failures.append(f'{context.turn["turn_id"]}: {type(exc).__name__}: {exc}')
            return dict(EMPTY_TURN)


class OpenAIAgent(_LLMAgent):
    """Needs `openai` and OPENAI_API_KEY."""

    provider = "openai"
    model = "gpt-4o-mini"

    def _client(self):
        from openai import OpenAI

        if not hasattr(self, "_openai"):
            load_dotenv()
            self._openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._openai

    def _complete(self, prompt: str) -> str:
        response = self._client().chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or "{}"


class GeminiAgent(_LLMAgent):
    """Needs `google-genai` and GEMINI_API_KEY (or GOOGLE_API_KEY).

    Uses `google.genai`, not the retired `google.generativeai`.
    """

    provider = "gemini"
    # Gemini retires model ids fairly aggressively; pass `model=` to pin a different one.
    model = "gemini-2.5-flash"

    def _client(self):
        from google import genai

        if not hasattr(self, "_gemini"):
            load_dotenv()
            key = os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
            self._gemini = genai.Client(api_key=key)
        return self._gemini

    def _complete(self, prompt: str) -> str:
        from google.genai import types

        response = self._client().models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        return response.text or "{}"
