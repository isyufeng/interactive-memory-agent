"""Export JSON Schemas for construction artifacts and runtime contracts."""

import json
from pathlib import Path

from memory_dataset.artifacts import AGENT_OPERATIONS, ARTIFACT_MODELS
from memory_dataset.eval.memory_api import ALL_STATUSES, LIVE_STATUSES


def _agent_output_schema() -> dict:
    """What a system under test returns after each user turn (protocol §0.3 and §3.1)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "AgentTurnOutput",
        "description": (
            "Frozen by specs/benchmark_protocol.md §3 (protocol 0.2.0). The operation "
            "enum is the agent-side vocabulary and is deliberately not equal to the gold "
            "vocabulary: no CONFIRM here, and UPDATE is allowed."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["assistant_text", "dialogue_act", "memory_operations"],
        "properties": {
            "assistant_text": {"type": "string"},
            "dialogue_act": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type"],
                "properties": {
                    "type": {"enum": ["RESPOND", "ASK_CLARIFICATION"]},
                    "target_slots": {"type": "array", "items": {"type": "string"}},
                },
            },
            "memory_operations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["op"],
                    "properties": {
                        "op": {"enum": list(AGENT_OPERATIONS)},
                        "target": {"type": ["string", "null"]},
                        "status": {
                            "enum": ["active", "tentative", "unresolved", None],
                            "description": (
                                "Added in protocol 0.2.0. Without it an agent cannot "
                                "express a tentative or unresolved belief, so gold states "
                                "in those buckets are unreachable and the evaluation protocol's "
                                "Tentative-as-Confirmed Rate is unmeasurable."
                            ),
                        },
                        "value": {},
                        "retires": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Added in protocol 0.2.0 (D-012). Slots this operation "
                                "moves to superseded, beyond `target` itself. Mirrors the "
                                "gold delta's plural `old_memory_ids`: without it an agent "
                                "cannot retire a refinement slot together with its canonical "
                                "slot, which gold does at S5T3, so full marks are unreachable."
                            ),
                        },
                        "evidence": {"type": "array", "items": {"type": "string"}},
                    },
                },
            },
            "retrieved_memory_ids": {"type": "array", "items": {"type": "string"}},
        },
    }


def _memory_api_schema() -> dict:
    """The benchmark memory API: the only channel that survives a session boundary.

    Derived from `eval/memory_api.py` so the contract and the implementation cannot
    drift; `tests/test_memory_api.py` asserts they stay in step.
    """
    record = {
        "type": "object",
        "additionalProperties": False,
        "required": ["record_id", "slot", "value", "status"],
        "properties": {
            "record_id": {"type": "string", "description": "Assigned by the API, never by the agent."},
            "slot": {"type": "string"},
            "value": {},
            "status": {"enum": list(ALL_STATUSES)},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "created_at_turn": {"type": "string"},
            "updated_at_turn": {"type": "string"},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "BenchmarkMemoryAPI",
        "description": (
            "Frozen alongside specs/benchmark_protocol.md (protocol 0.2.0). The runner "
            "owns the store; the agent holds a read-only handle, so nothing crosses a "
            "session boundary except through this interface. Record status mirrors the "
            "gold replay buckets, which is what makes agent state comparable to gold."
        ),
        "$defs": {
            "MemoryRecord": record,
            "SearchRequest": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "slot": {"type": ["string", "null"], "description": "Omit to search all live records."},
                    "limit": {"type": ["integer", "null"], "minimum": 1},
                },
                "description": (
                    "Results are truncated to runtime_limits.max_retrieved_records_per_turn; "
                    "asking for more is never an error. Only live records are returned."
                ),
            },
            "SearchResponse": {"type": "array", "items": {"$ref": "#/$defs/MemoryRecord"}},
            "WriteRequest": {
                "type": "object",
                "additionalProperties": False,
                "required": ["op"],
                "properties": {
                    "op": {"enum": list(AGENT_OPERATIONS)},
                    "target": {"type": ["string", "null"]},
                    "value": {},
                    "status": {"enum": ["active", "tentative", "unresolved", None],
                               "description": "Defaults to active."},
                    "retires": {"type": "array", "items": {"type": "string"},
                                "description": "Slots retired besides `target` (protocol 0.2.0, D-012)."},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                },
                "description": "One entry of an agent turn's memory_operations; see agent_output.schema.json.",
            },
            "JournalEntry": {
                "type": "object",
                "additionalProperties": False,
                "required": ["turn_id", "op", "slot", "accepted"],
                "properties": {
                    "turn_id": {"type": "string"},
                    "op": {"type": "string"},
                    "slot": {"type": ["string", "null"]},
                    "accepted": {"type": "boolean"},
                    "record_id": {"type": "string"},
                    "overwrote": {"description": "The value an UPDATE destroyed."},
                    "destructive": {"type": "boolean",
                                    "description": "UPDATE overwrote in place; feeds Destructive Update Rate."},
                    "retired_slots": {"type": "array", "items": {"type": "string"}},
                    "retracted": {"type": "boolean"},
                    "error": {"type": "string"},
                },
                "description": "What the store returns per operation. A rejected write is recorded, not raised.",
            },
        },
        "x_capacity": {
            "counts_toward_budget": [s for s in ALL_STATUSES if s != "retracted"],
            "live_statuses": list(LIVE_STATUSES),
            "note": (
                "runtime_limits.max_memory_records caps retained records, superseded "
                "history included. RETRACT is the only way to free capacity and purges "
                "the slot outright, trading superseded-retention accuracy for room."
            ),
        },
    }


def main() -> None:
    output = Path("schemas")
    output.mkdir(exist_ok=True)
    written = []
    # Steps 1-9: what the builder reads and writes today.
    for name, model in ARTIFACT_MODELS.items():
        path = output / f"{name}.schema.json"
        path.write_text(
            json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    # Step 0 §3.1: the agent-side contract lives next to the protocol, not in schemas/,
    # because it constrains systems under test rather than construction artifacts.
    specs = Path("specs")
    specs.mkdir(exist_ok=True)
    for name, builder in (
        ("agent_output.schema.json", _agent_output_schema),
        ("memory_api.schema.json", _memory_api_schema),
    ):
        path = specs / name
        path.write_text(
            json.dumps(builder(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        written.append(path)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
