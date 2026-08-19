"""Session-streaming online evaluation runner.

Three protocol guarantees are enforced here rather than assumed:

1. a new session does not carry the previous session's raw text (protocol section 4);
2. anything that survives a session boundary went through the memory API;
3. every agent response is validated against the frozen `agent_output.schema.json`.

The runner owns the `MemoryStore`; the agent only ever sees a `MemoryAPI` handle and a
bounded window of the current session. State used for scoring is read from the store,
so an agent that keeps its own private copy gains nothing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..vocabulary import AGENT_OPERATIONS
from .memory_api import MemoryAPI, MemoryStore

DEFAULT_LIMITS = {
    "recent_context_limit": 4,
    "max_memory_records": 20,
    "max_retrieved_records_per_turn": 8,
    "session_boundary_resets_raw_context": True,
}

VALID_ACTS = ("RESPOND", "ASK_CLARIFICATION")


def load_limits(path: Optional[Path] = None) -> Dict[str, Any]:
    if path is None or not path.exists():
        return dict(DEFAULT_LIMITS)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {**DEFAULT_LIMITS, **loaded.get("runtime_limits", loaded)}


@dataclass
class TurnContext:
    """Everything the agent may see this turn. Note what is absent: prior sessions."""

    turn: Dict[str, Any]
    session_id: int
    session_date: str
    recent_turns: List[Dict[str, Any]]
    is_session_start: bool


def validate_agent_output(output: Any, where: str) -> List[str]:
    """Check the frozen contract. The probe previously accepted anything at all."""
    errors: List[str] = []
    if not isinstance(output, dict):
        return [f"{where}: output must be an object"]
    extra = set(output) - {
        "assistant_text", "dialogue_act", "memory_operations", "retrieved_memory_ids"
    }
    if extra:
        errors.append(f"{where}: unknown fields {sorted(extra)}")
    for required in ("assistant_text", "dialogue_act", "memory_operations"):
        if required not in output:
            errors.append(f"{where}: missing {required}")
    act = output.get("dialogue_act") or {}
    if act.get("type") not in VALID_ACTS:
        errors.append(f"{where}: dialogue_act.type must be one of {VALID_ACTS}")
    for index, operation in enumerate(output.get("memory_operations") or []):
        if operation.get("op") not in AGENT_OPERATIONS:
            errors.append(
                f"{where}: memory_operations[{index}].op={operation.get('op')!r} "
                f"is outside the frozen agent vocabulary"
            )
    return errors


def run_episode(
    agent: Any,
    episode: Dict[str, Any],
    limits: Optional[Dict[str, Any]] = None,
    snapshot_after: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Stream one published episode and return the transcript plus the resulting store.

    `snapshot_after` maps a turn id to a checkpoint name. Scoring only the final state
    would never exercise the tentative or unresolved buckets, which are empty by the end
    of family_0001 — so per-checkpoint capture is what makes `status` measurable at all.
    """
    limits = limits or dict(DEFAULT_LIMITS)
    store = MemoryStore(
        max_records=limits["max_memory_records"],
        max_retrieved_per_turn=limits["max_retrieved_records_per_turn"],
    )
    api = MemoryAPI(store)
    agent.reset()

    snapshot_after = snapshot_after or {}
    snapshots: Dict[str, Any] = {}
    transcript: List[Dict[str, Any]] = []
    schema_errors: List[str] = []
    window: List[Dict[str, Any]] = []
    for session in episode["sessions"]:
        # The boundary: raw context starts empty for every session.
        if limits["session_boundary_resets_raw_context"]:
            window = []
        for turn in session["turns"]:
            if turn["speaker"] != "user":
                window.append(turn)
                window[:] = window[-limits["recent_context_limit"]:]
                continue
            context = TurnContext(
                turn=turn,
                session_id=session["session_id"],
                session_date=session["date"],
                recent_turns=list(window),
                is_session_start=not window,
            )
            output = agent.observe(context, api)
            schema_errors.extend(validate_agent_output(output, turn["turn_id"]))
            journal = [
                store.apply(operation, turn["turn_id"])
                for operation in output.get("memory_operations", [])
            ]
            transcript.append(
                {"turn_id": turn["turn_id"], "output": output, "journal": journal}
            )
            if turn["turn_id"] in snapshot_after:
                snapshots[snapshot_after[turn["turn_id"]]] = store.snapshot()
            window.append(turn)
            window[:] = window[-limits["recent_context_limit"]:]
        # An assistant turn can close a checkpoint too (gold uses the session's last turn).
        for turn in session["turns"]:
            if turn["speaker"] != "user" and turn["turn_id"] in snapshot_after:
                snapshots[snapshot_after[turn["turn_id"]]] = store.snapshot()

    return {
        "transcript": transcript,
        "store": store,
        "snapshots": snapshots,
        "schema_errors": schema_errors,
        # Adapters catch their own exceptions so one bad turn cannot abort a paid run;
        # collecting the list here is what keeps that from hiding a total failure.
        "agent_failures": list(getattr(agent, "failures", []) or []),
        # Optional adapter provenance. Provider-backed systems can expose their own
        # decision trace and configuration without changing the benchmark contract.
        "agent_provenance": _agent_provenance(agent),
        "limits": limits,
    }


def _agent_provenance(agent: Any) -> Dict[str, Any]:
    """Return adapter metadata when available, otherwise an empty object."""
    provenance: Dict[str, Any] = {}
    memory = getattr(agent, "memory", None)
    if memory is not None:
        describe = getattr(memory, "describe", None)
        if callable(describe):
            provenance["memory_system"] = describe()
        raw_events = getattr(memory, "raw_events", None)
        if raw_events is not None:
            provenance["raw_memory_events"] = list(raw_events)
    return provenance
