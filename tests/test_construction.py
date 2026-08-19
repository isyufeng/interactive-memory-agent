import json
from copy import deepcopy
from pathlib import Path

import yaml

from memory_dataset.construction import (
    build_counterfactual_variants,
    derive_variant_annotation_bundle,
    validate_episode_evidence_keywords,
    validate_dialogue,
    validate_lifecycle_annotations,
    validate_variant_annotation_bundle,
)


def test_each_unit_evidence_keyword_must_appear_in_cited_dialogue_turns():
    spec = Path("episode_specs/family_0003")
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())

    assert validate_episode_evidence_keywords(graph["memory_units"], dialogue) == []

    broken = deepcopy(dialogue)
    broken["sessions"][1]["turns"][0]["text"] = "The pilot sample will be eight dogs."
    errors = validate_episode_evidence_keywords(graph["memory_units"], broken)

    assert any("m_0003_06" in error and "Tuesday" in error for error in errors)


def test_each_base_unit_must_declare_evidence_keywords():
    spec = Path("episode_specs/family_0003")
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())

    graph["memory_units"][0]["provenance"]["episode_evidence_keywords"] = []
    errors = validate_episode_evidence_keywords(graph["memory_units"], dialogue)

    assert any("m_0003_01 has no episode evidence keywords" in error for error in errors)


def test_generic_validator_has_no_fixed_session_count():
    spec = Path("episode_specs/family_0001")
    plan = yaml.safe_load((spec / "session_plan.yaml").read_text())
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())
    report = validate_dialogue(dialogue, graph, plan)
    assert report["passed"] is True
    assert report["session_count"] == len(plan["sessions"])


def test_must_not_store_turns_are_checked_in_both_directions():
    spec = Path("episode_specs/family_0001")
    annotations = yaml.safe_load((spec / "steps_6_9.yaml").read_text())
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())

    incomplete_graph = deepcopy(graph)
    incomplete_graph["must_not_store_turns"].remove("S6T1")
    report = validate_lifecycle_annotations(annotations, dialogue, incomplete_graph)

    assert report["passed"] is False
    assert any(
        "missing_from_graph=['S6T1']" in error for error in report["errors"]
    )


def test_must_store_introduction_requires_matching_delta():
    spec = Path("episode_specs/family_0001")
    annotations = yaml.safe_load((spec / "steps_6_9.yaml").read_text())
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())

    annotations["memory_deltas"] = [
        row for row in annotations["memory_deltas"] if row["checkpoint"] != "after_S4T9"
    ]
    report = validate_lifecycle_annotations(annotations, dialogue, graph)

    assert report["passed"] is False
    assert any(
        "c_s4t9_professor_candidates: introduces m_0001_11" in error
        for error in report["errors"]
    )


def test_confirm_cannot_change_memory_value():
    spec = Path("episode_specs/family_0001")
    annotations = yaml.safe_load((spec / "steps_6_9.yaml").read_text())
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())

    turn = next(
        row for row in annotations["candidate_memory_turns"] if row["turn_id"] == "S3T7"
    )
    minor = next(candidate for candidate in turn["candidates"] if candidate["memory_id"] == "m_0001_06")
    minor["gold_operation"] = "CONFIRM"
    minor_checkpoint = next(
        row for row in annotations["memory_deltas"] if row["checkpoint"] == "after_S3T7"
    )
    minor_delta = next(
        delta for delta in minor_checkpoint["gold_delta"] if delta["new_memory_id"] == "m_0001_06"
    )
    minor_delta["op"] = "CONFIRM"

    report = validate_lifecycle_annotations(annotations, dialogue, graph)

    assert report["passed"] is False
    assert any("CONFIRM changes the stored value" in error for error in report["errors"])


def test_all_counterfactual_variants_have_complete_scoring_bundles():
    spec = Path("episode_specs/family_0001")
    annotations = yaml.safe_load((spec / "steps_6_9.yaml").read_text())
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())
    episodes = build_counterfactual_variants(dialogue, annotations)
    variant_specs = {
        item["variant_id"]: item for item in annotations["counterfactual_family"]["variants"]
    }
    base_turn_ids = {
        turn["turn_id"] for session in dialogue["sessions"] for turn in session["turns"]
    }
    for variant_id, episode in episodes.items():
        bundle = derive_variant_annotation_bundle(
            graph, annotations, variant_specs[variant_id], episode
        )
        report = validate_variant_annotation_bundle(bundle, episode, base_turn_ids)
        assert report["passed"] is True
        assert len(bundle["candidate_memory_turns"]) > 0
        assert len(bundle["memory_deltas"]) > 0
        assert len(bundle["gold_states"]) > 0
        assert len(bundle["clarification_checkpoints"]) > 0


def test_candidate_value_must_agree_with_the_unit_it_links():
    """Reference checks only prove the id exists; this catches the two disagreeing."""
    spec = Path("episode_specs/family_0001")
    annotations = yaml.safe_load((spec / "steps_6_9.yaml").read_text())
    graph = json.loads((spec / "memory_graph.json").read_text())
    dialogue = json.loads((spec / "dialogue_draft.json").read_text())

    broken = deepcopy(annotations)
    for row in broken["candidate_memory_turns"]:
        hit = next((c for c in row["candidates"] if c.get("memory_id")), None)
        if hit:
            hit["value"] = "a value the linked unit does not hold"
            break
    report = validate_lifecycle_annotations(broken, dialogue, graph)

    assert report["passed"] is False
    assert any("disagrees with" in error for error in report["errors"])
