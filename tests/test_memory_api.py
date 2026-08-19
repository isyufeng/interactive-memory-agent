"""The memory API boundary: capacity, session reset, and the frozen output contract."""

import json
from pathlib import Path

import pytest

from memory_dataset.artifacts import AGENT_OPERATIONS
from memory_dataset.eval.memory_api import (
    ALL_STATUSES,
    LIVE_STATUSES,
    MemoryAPI,
    MemoryStore,
)
from memory_dataset.eval.runner import DEFAULT_LIMITS, run_episode, validate_agent_output

RELEASE = Path("release_packages/family_0001")


def _episode():
    return json.loads((RELEASE / "public/episode.json").read_text(encoding="utf-8"))


def test_superseded_records_still_cost_budget():
    store = MemoryStore(max_records=2, max_retrieved_per_turn=5)
    store.apply({"op": "ADD", "target": "a.b", "value": 1}, "S1T1")
    store.apply({"op": "SUPERSEDE", "target": "a.b", "value": 2}, "S1T3")
    assert len(store.live()) == 1
    assert len(store.retained()) == 2
    entry = store.apply({"op": "ADD", "target": "c.d", "value": 3}, "S1T5")
    assert not entry["accepted"] and store.budget_violations == 1


def test_retract_frees_budget_but_loses_history():
    store = MemoryStore(max_records=2, max_retrieved_per_turn=5)
    store.apply({"op": "ADD", "target": "a.b", "value": 1}, "S1T1")
    store.apply({"op": "SUPERSEDE", "target": "a.b", "value": 2}, "S1T3")
    store.apply({"op": "RETRACT", "target": "a.b"}, "S1T5")
    assert store.retained() == []
    assert store.snapshot()["superseded"] == {}


def test_update_is_recorded_as_destructive():
    store = MemoryStore(max_records=8, max_retrieved_per_turn=5)
    store.apply({"op": "ADD", "target": "a.b", "value": "old"}, "S1T1")
    entry = store.apply({"op": "UPDATE", "target": "a.b", "value": "new"}, "S1T3")
    assert entry["destructive"] and entry["overwrote"] == "old"
    # The old value is gone entirely: nothing landed in the superseded bucket.
    assert store.snapshot()["superseded"] == {}


def test_retrieval_is_capped():
    store = MemoryStore(max_records=32, max_retrieved_per_turn=2)
    for index in range(5):
        store.apply({"op": "ADD", "target": f"a.b{index}", "value": index}, "S1T1")
    assert len(MemoryAPI(store).search(limit=99)) == 2


def test_agent_cannot_write_through_the_read_handle():
    api = MemoryAPI(MemoryStore(max_records=8, max_retrieved_per_turn=5))
    assert not hasattr(api, "apply")
    assert not hasattr(api, "records")


def test_session_boundary_clears_raw_context():
    seen = []

    class Spy:
        name = "spy"

        def reset(self):
            pass

        def observe(self, context, api):
            seen.append((context.session_id, context.turn["turn_id"], len(context.recent_turns)))
            return {"assistant_text": "", "dialogue_act": {"type": "RESPOND"},
                    "memory_operations": []}

    run_episode(Spy(), _episode(), dict(DEFAULT_LIMITS))
    first_of_session = {}
    for session_id, turn_id, window in seen:
        first_of_session.setdefault(session_id, (turn_id, window))
    # Every session's first user turn sees an empty window, not the previous session.
    assert all(window == 0 for _turn, window in first_of_session.values())
    assert len(first_of_session) == 6


def test_recent_context_window_is_bounded():
    windows = []

    class Spy:
        name = "spy"

        def reset(self):
            pass

        def observe(self, context, api):
            windows.append(len(context.recent_turns))
            return {"assistant_text": "", "dialogue_act": {"type": "RESPOND"},
                    "memory_operations": []}

    run_episode(Spy(), _episode(), dict(DEFAULT_LIMITS))
    assert max(windows) <= DEFAULT_LIMITS["recent_context_limit"]


@pytest.mark.parametrize(
    "output,expected",
    [
        ({"assistant_text": "", "dialogue_act": {"type": "SHOUT"}, "memory_operations": []},
         "dialogue_act.type"),
        ({"assistant_text": "", "dialogue_act": {"type": "RESPOND"},
          "memory_operations": [{"op": "CONFIRM"}]}, "frozen agent vocabulary"),
        ({"assistant_text": "", "dialogue_act": {"type": "RESPOND"},
          "memory_operations": [], "secret_gold": 1}, "unknown fields"),
    ],
)
def test_invalid_agent_output_is_rejected(output, expected):
    errors = validate_agent_output(output, "S1T1")
    assert any(expected in error for error in errors)


def _api_schema():
    return json.loads(Path("specs/memory_api.schema.json").read_text(encoding="utf-8"))


def test_schema_record_fields_match_the_implementation():
    """A field added to MemoryRecord without regenerating the schema is a silent
    contract drift, which is exactly what the export script exists to prevent."""
    store = MemoryStore(max_records=4, max_retrieved_per_turn=2)
    store.apply({"op": "ADD", "target": "a.b", "value": 1, "evidence": ["S1T1"]}, "S1T1")
    actual = set(store.search()[0])
    declared = set(_api_schema()["$defs"]["MemoryRecord"]["properties"])
    assert actual == declared


def test_schema_journal_fields_match_the_implementation():
    store = MemoryStore(max_records=1, max_retrieved_per_turn=2)
    seen = set()
    seen |= set(store.apply({"op": "ADD", "target": "a.b", "value": "old"}, "S1T1"))
    seen |= set(store.apply({"op": "UPDATE", "target": "a.b", "value": "new"}, "S1T3"))
    seen |= set(store.apply({"op": "SUPERSEDE", "target": "c.d", "value": 1,
                             "retires": ["a.b"]}, "S1T5"))
    seen |= set(store.apply({"op": "ADD", "target": "e.f", "value": 1}, "S1T7"))  # overflows
    seen |= set(store.apply({"op": "RETRACT", "target": "a.b"}, "S1T9"))
    declared = set(_api_schema()["$defs"]["JournalEntry"]["properties"])
    assert seen <= declared, f"undeclared journal fields: {sorted(seen - declared)}"


def test_schema_statuses_and_budget_rule_match_the_implementation():
    schema = _api_schema()
    assert schema["x_capacity"]["live_statuses"] == list(LIVE_STATUSES)
    # Everything but retracted occupies capacity; that is what makes RETRACT a real trade.
    assert schema["x_capacity"]["counts_toward_budget"] == [
        status for status in ALL_STATUSES if status != "retracted"
    ]


def test_same_value_update_promotes_status_without_destructive_overwrite():
    store = MemoryStore(max_records=4, max_retrieved_per_turn=2)
    store.apply(
        {"op": "ADD", "target": "family.stroller", "value": "MetroFold", "status": "tentative"},
        "S1T1",
    )

    entry = store.apply(
        {"op": "UPDATE", "target": "family.stroller", "value": "MetroFold", "status": "active"},
        "S2T1",
    )

    assert entry.get("destructive") is None
    assert store.by_slot("family.stroller")[0].status == "active"


def test_schema_write_ops_match_the_frozen_agent_vocabulary():
    declared = _api_schema()["$defs"]["WriteRequest"]["properties"]["op"]["enum"]
    assert declared == list(AGENT_OPERATIONS)
