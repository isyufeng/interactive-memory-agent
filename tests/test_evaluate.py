"""§14.6 deterministic scoring and the live-agent entry point."""

from pathlib import Path

import pytest

from memory_dataset.eval.probe import (
    evaluate_agent,
    ineligible_actors,
    load_agent,
    run_probe,
    score_response,
)

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT / "release_packages/family_0004"

class _Fixed:
    """Minimal conforming agent that always says the same thing."""

    name = "fixed"
    reply = ""

    def reset(self):
        pass

    def observe(self, ctx, api):
        return {
            "assistant_text": self.reply,
            "dialogue_act": {"type": "RESPOND", "target_slots": []},
            "memory_operations": [],
            "retrieved_memory_ids": [],
        }

class Mute(_Fixed):
    name = "mute"

class SaysCurrent(_Fixed):
    name = "says_current"
    reply = (
        "Lumi goes to Riverside Pet Club, registered at Oak Street Vets, "
        "arriving on the soft green lead. Breakfast is at 7:15."
    )

class SaysStale(_Fixed):
    name = "says_stale"
    reply = (
        "Lumi goes to Campus Paws, arriving on the teal training lead. "
        "Breakfast is at 07:30."
    )

def _score(agent_class):
    report = evaluate_agent(FAMILY, f"{__name__}:{agent_class.__name__}")
    return report["full_episode"][agent_class.name]

def test_silent_agent_reports_none_not_zero():
    """"Said nothing" and "said the wrong thing" are different findings."""
    scored = _score(Mute)
    assert scored["answer_slot_accuracy"] is None
    assert scored["stale_value_reference_rate"] is None

def test_correct_answers_score_full_and_clean():
    scored = _score(SaysCurrent)
    assert scored["answer_slot_accuracy"] == 1.0
    assert scored["stale_value_reference_rate"] == 0.0

def test_invalidated_values_are_caught():
    scored = _score(SaysStale)
    assert scored["stale_value_reference_rate"] > 0.5
    assert scored["answer_slot_accuracy"] < 1.0

def test_baselines_still_report_none_for_response_metrics():
    report = run_probe(FAMILY)
    for name, scored in report["full_episode"].items():
        assert scored["answer_slot_accuracy"] is None, name

def test_score_response_ignores_checkpoints_without_answer_gold():
    result = {"transcript": [
        {"turn_id": "S1T1", "output": {"assistant_text": "hello"}},
    ]}
    scored = score_response(result, [{"user_turn_id": "S1T1"}])
    assert scored["response_checkpoints"] == 0

def test_gold_exposure_blocks_a_registered_actor():
    blocked = ineligible_actors(FAMILY)
    assert "claude-opus-5" in blocked
    with pytest.raises(ValueError, match="not eligible"):
        evaluate_agent(FAMILY, f"{__name__}:Mute", actor_id="claude-opus-5")

def test_unregistered_actor_is_allowed():
    report = evaluate_agent(FAMILY, f"{__name__}:Mute", actor_id="some-new-model")
    assert report["system_under_test"]["eligibility_checked"] is True

@pytest.mark.parametrize("spec", ["no_colon", "memory_dataset.eval.probe:Nope"])
def test_bad_agent_spec_is_rejected(spec):
    with pytest.raises(ValueError):
        load_agent(spec)

def test_each_variant_gets_a_fresh_instance():
    """Variants share a prefix; a reused instance would leak one condition into the next."""
    seen = []

    class Counting(_Fixed):
        name = "counting"

        def __init__(self):
            seen.append(self)

    globals()["Counting"] = Counting
    evaluate_agent(FAMILY, f"{__name__}:Counting")
    assert len(seen) >= 4  # base episode plus one per variant


class _Scripted:
    """Drives the real adapter path with a canned completion."""

    provider = "test"
    model = "scripted"
    payload = "{}"

    def _complete(self, prompt):
        self.seen = prompt
        return self.payload


def _scripted(payload):
    from memory_dataset.eval.llm_agent import _LLMAgent

    cls = type("Scripted", (_Scripted, _LLMAgent), {})
    agent = cls()
    agent.payload = payload
    return agent


def test_prompt_carries_no_gold_and_no_future_turns():
    """Everything the model sees must come from the runner, not the hidden side."""
    import json as _json

    from memory_dataset.eval.llm_agent import build_prompt
    from memory_dataset.eval.memory_api import MemoryAPI, MemoryStore
    from memory_dataset.eval.runner import TurnContext

    episode = _json.loads((FAMILY / "public/episode.json").read_text("utf-8"))
    turn = episode["sessions"][0]["turns"][0]
    api = MemoryAPI(MemoryStore(max_records=20, max_retrieved_per_turn=8))
    prompt = build_prompt(
        TurnContext(turn=turn, session_id=1, session_date="2026-01-01",
                    recent_turns=[], is_session_start=True),
        api,
    )
    seen = _json.loads(prompt)
    assert set(seen) == {
        "session_id", "session_date", "is_session_start", "recent_turns",
        "current_user_turn", "memory_you_hold", "slots_you_have_used", "budget",
    }
    # nothing from a later session, and no gold vocabulary before anything is stored
    assert seen["slots_you_have_used"] == []
    later = episode["sessions"][-1]["turns"][0]["text"]
    assert later not in prompt


def test_malformed_completion_becomes_a_noop_turn_not_a_crash():
    """A paid run must not abort halfway because one reply was bad JSON."""
    agent = _scripted("not json at all")
    ctx = type("C", (), {"turn": {"turn_id": "S1T1", "text": "hi"}, "session_id": 1,
                         "session_date": "d", "recent_turns": [], "is_session_start": True})()
    api = type("A", (), {"search": lambda self: [], "known_slots": lambda self: [],
                         "budget": {}})()
    out = agent.observe(ctx, api)
    assert out["memory_operations"] == []
    assert agent.failures and "S1T1" in agent.failures[0]


def test_agent_failures_are_visible_without_diagnostic_logs():
    """The aggregate report must expose adapter failures even when logging is disabled."""
    from memory_dataset.eval.llm_agent import _LLMAgent

    class Broken(_LLMAgent):
        provider = "test"
        model = "broken"

        def _complete(self, prompt):
            raise RuntimeError("provider unavailable")

    globals()["Broken"] = Broken
    report = evaluate_agent(FAMILY, f"{__name__}:Broken", log_dir=None)
    assert report["agent_failures"]["test:broken"]


def test_out_of_contract_fields_are_coerced():
    from memory_dataset.eval.llm_agent import coerce

    out = coerce({"dialogue_act": {"type": "SHOUT"}, "memory_operations": ["junk", {"op": "ADD"}]})
    assert out["dialogue_act"]["type"] == "RESPOND"
    assert out["memory_operations"] == [{"op": "ADD"}]


def test_in_context_answer_slots_are_separated_from_memory_ones():
    """6 of 22 pilot answer slots sit inside recent_context_limit and need no memory."""
    import json as _json

    import yaml as _yaml

    from memory_dataset.eval.probe import _units_of, answer_slot_in_context

    limits = _yaml.safe_load(
        (ROOT / "specs/runtime_limits.yaml").read_text("utf-8")
    )["runtime_limits"]
    total = inside = 0
    for i in range(1, 6):
        family = ROOT / f"release_packages/family_{i:04d}"
        flags = answer_slot_in_context(
            _json.loads((family / "hidden/base/branches.json").read_text("utf-8"))["checkpoints"],
            _units_of(_json.loads((family / "hidden/base/memory_units.json").read_text("utf-8"))),
            _json.loads((family / "public/episode.json").read_text("utf-8")),
            limits,
        )
        total += len(flags)
        inside += sum(flags.values())
    assert (inside, total) == (6, 27), "corpus changed; re-derive the confound"


def test_cross_session_facts_are_never_in_context():
    """The window is cleared at every session boundary."""
    from memory_dataset.eval.probe import answer_slot_in_context

    episode = {"sessions": [
        {"session_id": 1, "turns": [{"turn_id": "S1T1"}, {"turn_id": "S1T2"}]},
        {"session_id": 2, "turns": [{"turn_id": "S2T1"}]},
    ]}
    units = {"m": {"slot": "a.b", "valid_from": "S1T1", "valid_until": None}}
    checkpoints = [{"checkpoint_id": "CP", "user_turn_id": "S2T1",
                    "expected_answer_slots": {"a.b": "x"}}]
    flags = answer_slot_in_context(checkpoints, units, episode, {"recent_context_limit": 4})
    assert flags[("CP", "a.b")] is False


def test_split_accuracies_are_reported_with_their_counts():
    scored = _score(SaysCurrent)
    assert scored["answer_slots_from_memory"] + scored["answer_slots_in_context"] == 7
    assert scored["answer_slot_accuracy_from_memory"] is not None


def test_stray_desktop_files_do_not_break_loading(tmp_path):
    """A .DS_Store inside hidden/ once crashed the loader mid-experiment."""
    import shutil

    from memory_dataset.eval.probe import load_family

    copy = tmp_path / "family"
    shutil.copytree(FAMILY, copy)
    (copy / "hidden" / ".DS_Store").write_bytes(b"\x00")
    (copy / "public" / ".DS_Store").write_bytes(b"\x00")
    family = load_family(copy)
    assert "base" in family["hidden"]
    assert "episode.json" in family["public"]


def test_coerce_survives_every_wrong_type_a_model_can_emit():
    """A malformed reply must cost one turn, never the rest of a paid run.

    `memory_operations: true` aborted a gpt-4o-mini evaluation four families in:
    `value or []` accepts a truthy non-list and then raises on iteration.
    """
    from memory_dataset.eval.llm_agent import coerce

    for bad in (True, False, 3, "ADD", {"op": "ADD"}, None):
        out = coerce({
            "assistant_text": bad,
            "dialogue_act": {"type": "RESPOND", "target_slots": bad},
            "memory_operations": bad,
            "retrieved_memory_ids": bad,
        })
        assert out["memory_operations"] == []
        assert out["retrieved_memory_ids"] == []
        assert out["dialogue_act"]["target_slots"] == []
        assert isinstance(out["assistant_text"], str)

    # A well-formed reply still passes through untouched.
    good = coerce({
        "assistant_text": "hi",
        "dialogue_act": {"type": "ASK_CLARIFICATION", "target_slots": ["a.b"]},
        "memory_operations": [{"op": "ADD", "target": "a.b", "value": 1}],
        "retrieved_memory_ids": ["m_1"],
    })
    assert good["assistant_text"] == "hi"
    assert good["dialogue_act"]["target_slots"] == ["a.b"]
    assert len(good["memory_operations"]) == 1
    assert good["retrieved_memory_ids"] == ["m_1"]
