import json
from copy import deepcopy
from pathlib import Path

import yaml

from memory_dataset.position_audit import (
    audit_corpus_session_patterns,
    audit_position_diversity,
    load_dataset_policy,
)

SPEC = Path("episode_specs/family_0002")


def _artifacts():
    dialogue = json.loads((SPEC / "dialogue_draft.json").read_text())
    graph = json.loads((SPEC / "memory_graph.json").read_text())
    annotations = yaml.safe_load((SPEC / "steps_6_9.yaml").read_text())
    policy = load_dataset_policy(Path("specs/dataset_construction_policy.yaml"))
    return dialogue, graph, annotations, policy


def test_family_0002_passes_position_diversity_policy():
    dialogue, graph, annotations, policy = _artifacts()
    report = audit_position_diversity(
        "family_0002", dialogue, graph, annotations, policy
    )

    assert report["enforced"] is True
    assert report["passed"] is True
    assert report["observations"]["distinct_critical_turn_indices"] == [1, 3, 5, 7, 9]
    assert min(
        item["session_span"]
        for item in report["observations"]["decisive_evidence_spans"]
    ) >= 3


def test_audit_rejects_fixed_critical_transition_position():
    dialogue, graph, annotations, policy = _artifacts()
    broken = deepcopy(annotations)
    for checkpoint in broken["memory_deltas"]:
        for delta in checkpoint["gold_delta"]:
            if delta["op"] in {
                "CONFIRM", "SUPERSEDE", "MARK_UNRESOLVED", "RESOLVE", "RETRACT", "EXPIRE"
            }:
                delta["source"] = ["S1T3"]

    report = audit_position_diversity("family_0002", dialogue, graph, broken, policy)

    assert report["passed"] is False
    assert report["checks"]["minimum_distinct_critical_turn_indices"] is False
    assert report["checks"]["maximum_single_critical_turn_index_ratio"] is False


def test_audit_rejects_critical_transitions_clustered_in_one_session():
    dialogue, graph, annotations, policy = _artifacts()
    broken = deepcopy(annotations)
    replacement_turns = ["S1T1", "S1T3", "S1T5", "S1T7", "S1T9"]
    index = 0
    for checkpoint in broken["memory_deltas"]:
        for delta in checkpoint["gold_delta"]:
            if delta["op"] in {
                "CONFIRM", "SUPERSEDE", "MARK_UNRESOLVED", "RESOLVE", "RETRACT", "EXPIRE"
            }:
                delta["source"] = [replacement_turns[index % len(replacement_turns)]]
                index += 1

    report = audit_position_diversity("family_0002", dialogue, graph, broken, policy)

    assert report["checks"]["minimum_distinct_critical_session_indices"] is False
    assert report["checks"]["maximum_single_critical_session_ratio"] is False


def test_corpus_audit_rejects_a_copied_session_skeleton():
    _, _, annotations, policy = _artifacts()
    repeated = {
        f"family_{number:04d}": deepcopy(annotations) for number in range(2, 7)
    }

    report = audit_corpus_session_patterns(repeated, policy)

    assert report["enforced"] is True
    assert report["passed"] is False
    assert report["max_identical_pattern_ratio"] == 1.0


def test_downstream_operator_coverage_rejects_an_unqueried_expiry():
    dialogue, graph, annotations, policy = _artifacts()
    policy = deepcopy(policy)
    policy["downstream_operator_coverage_for_family_0002"] = {
        "required_operations": ["RETRACT"]
    }
    broken = deepcopy(annotations)
    for checkpoint in broken["clarification_checkpoints"]:
        checkpoint["invalid_values"] = [
            value
            for value in checkpoint.get("invalid_values", [])
            if value != "cousin's van"
        ]

    report = audit_position_diversity(
        "family_0002", dialogue, graph, broken, policy
    )

    assert report["checks"]["required_downstream_operator_coverage"] is False
