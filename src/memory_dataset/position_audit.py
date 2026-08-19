"""Corpus-safe audits for lifecycle-operation and transient-detail positions.

The authored positions are deterministic, but their distribution must not expose a
shortcut such as "every meaningful transition happens at T3".  This module reads no
family-specific IDs: thresholds and optional coverage requirements live in the dataset
policy, while observations are derived from dialogue, graph and step 6-9 annotations.
"""

import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from .vocabulary import parse_turn_position

FAMILY_NUMBER = re.compile(r"^family_(\d+)$")
STATE_TRANSITIONS = {
    "CONFIRM",
    "SUPERSEDE",
    "MARK_UNRESOLVED",
    "RESOLVE",
    "RETRACT",
    "EXPIRE",
}


def load_dataset_policy(path: Path) -> Dict[str, Any]:
    """Load the human-readable policy used by both construction and standalone audit."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _position(turn_id: str) -> Tuple[int, int]:
    return parse_turn_position(turn_id)


def _distribution(turn_ids: Iterable[str]) -> Dict[str, int]:
    counts = Counter(_position(turn_id)[1] for turn_id in turn_ids)
    return {f"T{index}": counts[index] for index in sorted(counts)}


def _session_distribution(turn_ids: Iterable[str]) -> Dict[str, int]:
    counts = Counter(_position(turn_id)[0] for turn_id in turn_ids)
    return {f"S{index}": counts[index] for index in sorted(counts)}


def _active_unresolved_unit(
    units: List[Dict[str, Any]], slot: str, trigger: Tuple[int, int]
) -> Optional[Dict[str, Any]]:
    for unit in units:
        if unit["slot"] != slot or unit["status"] != "unresolved":
            continue
        start = _position(unit["valid_from"])
        end = _position(unit["valid_until"]) if unit.get("valid_until") else None
        if start <= trigger and (end is None or trigger < end):
            return unit
    return None


def _earliest_ancestor_session(
    unit: Dict[str, Any], units_by_id: Dict[str, Dict[str, Any]]
) -> int:
    sessions = [_position(unit["valid_from"])[0]]
    for memory_id in unit.get("supersedes", []):
        ancestor = units_by_id.get(memory_id)
        if ancestor is not None:
            sessions.append(_earliest_ancestor_session(ancestor, units_by_id))
    return min(sessions)


def audit_position_diversity(
    family_id: str,
    dialogue: Dict[str, Any],
    graph: Dict[str, Any],
    annotations: Dict[str, Any],
    policy: Dict[str, Any],
) -> Dict[str, Any]:
    """Return observations and explicit pass/fail checks for one authored family."""
    deltas = [
        delta
        for checkpoint in annotations.get("memory_deltas", [])
        for delta in checkpoint["gold_delta"]
    ]
    all_operation_turns = [
        source
        for delta in deltas
        if delta["op"] != "NOOP"
        for source in delta.get("source", [])
    ]
    critical_turns = [
        source
        for delta in deltas
        if delta["op"] in STATE_TRANSITIONS
        for source in delta.get("source", [])
    ]
    critical_indices = [_position(turn_id)[1] for turn_id in critical_turns]
    critical_counts = Counter(critical_indices)
    max_ratio = (
        max(critical_counts.values()) / len(critical_indices) if critical_indices else 1.0
    )
    critical_sessions = [_position(turn_id)[0] for turn_id in critical_turns]
    critical_session_counts = Counter(critical_sessions)
    max_session_ratio = (
        max(critical_session_counts.values()) / len(critical_sessions)
        if critical_sessions
        else 1.0
    )

    transient_turns = [
        row["turn_id"]
        for row in annotations.get("candidate_memory_turns", [])
        if row.get("candidates")
        and all(item.get("storage_label") == "must_not_store" for item in row["candidates"])
    ]
    transient_openings = [turn_id for turn_id in transient_turns if _position(turn_id)[1] == 1]
    transient_opening_ratio = (
        len(transient_openings) / len(transient_turns) if transient_turns else 0.0
    )

    units = graph.get("memory_units", [])
    units_by_id = {unit["memory_id"]: unit for unit in units}
    spans = []
    for checkpoint in annotations.get("clarification_checkpoints", []):
        if not checkpoint.get("clarification_required"):
            continue
        trigger = _position(checkpoint["user_turn_id"])
        for slot in checkpoint.get("required_slots", []):
            unresolved = _active_unresolved_unit(units, slot, trigger)
            if unresolved is None:
                continue
            evidence_session = _earliest_ancestor_session(unresolved, units_by_id)
            spans.append(
                {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "slot": slot,
                    "earliest_decisive_evidence_session": evidence_session,
                    "trigger_session": trigger[0],
                    "session_span": trigger[0] - evidence_session,
                }
            )

    position_rules = policy["operation_position_diversity"]
    span_rules = policy["memory_span"]
    clarification_rules = policy.get(f"clarification_coverage_for_{family_id}", {})
    lifecycle_rules = policy.get(f"lifecycle_coverage_for_{family_id}", {})
    downstream_rules = policy.get(
        f"downstream_operator_coverage_for_{family_id}", {}
    )
    operation_counts = Counter(delta["op"] for delta in deltas)
    required_clarifications = sum(
        bool(item.get("clarification_required"))
        for item in annotations.get("clarification_checkpoints", [])
    )
    negative_clarifications = sum(
        not bool(item.get("clarification_required"))
        for item in annotations.get("clarification_checkpoints", [])
    )
    downstream_coverage: Dict[str, bool] = {}
    for operation in downstream_rules.get("required_operations", []):
        covered = False
        for delta in (item for item in deltas if item["op"] == operation):
            source_positions = [_position(source) for source in delta.get("source", [])]
            if not source_positions:
                continue
            old_ids = list(delta.get("old_memory_ids", []))
            if delta.get("old_memory_id"):
                old_ids.append(delta["old_memory_id"])
            old_values = [
                units_by_id[memory_id]["value"]
                for memory_id in old_ids
                if memory_id in units_by_id
            ]
            for checkpoint in annotations.get("clarification_checkpoints", []):
                if _position(checkpoint["user_turn_id"]) <= max(source_positions):
                    continue
                referenced_slots = set(checkpoint.get("required_slots", [])) | set(
                    checkpoint.get("expected_answer_slots", {})
                )
                invalid_values = checkpoint.get("invalid_values", [])
                if delta["target"] in referenced_slots or any(
                    value in invalid_values for value in old_values
                ):
                    covered = True
                    break
            if covered:
                break
        downstream_coverage[operation] = covered

    checks = {
        "minimum_distinct_critical_turn_indices": (
            len(set(critical_indices))
            >= position_rules["min_distinct_turn_indices_per_family"]
        ),
        "maximum_single_critical_turn_index_ratio": (
            max_ratio <= position_rules["max_single_turn_index_ratio_per_family"]
        ),
        "minimum_distinct_critical_session_indices": (
            len(set(critical_sessions))
            >= position_rules["min_distinct_session_indices_per_family"]
        ),
        "maximum_single_critical_session_ratio": (
            max_session_ratio <= position_rules["max_single_session_ratio_per_family"]
        ),
        "critical_operation_outside_T3": (
            (not position_rules.get("require_critical_operations_outside_t3"))
            or any(index != 3 for index in critical_indices)
        ),
        "maximum_transient_session_opening_ratio": (
            transient_opening_ratio
            <= position_rules["max_transient_session_opening_ratio_per_family"]
        ),
        "minimum_decisive_evidence_session_span": (
            bool(spans)
            and min(item["session_span"] for item in spans)
            >= span_rules["min_decisive_evidence_session_span"]
        ),
        "required_clarification_coverage": (
            required_clarifications >= clarification_rules.get("min_required_checkpoints", 0)
        ),
        "negative_clarification_coverage": (
            negative_clarifications
            >= clarification_rules.get("min_no_clarification_checkpoints", 0)
        ),
        "required_lifecycle_operations": set(
            lifecycle_rules.get("required_operations", [])
        ).issubset(operation_counts),
        "required_downstream_operator_coverage": all(
            downstream_coverage.values()
        ),
    }
    family_match = FAMILY_NUMBER.match(family_id)
    family_number = int(family_match.group(1)) if family_match else None
    enforced = family_number is not None and family_number >= policy.get(
        "enforce_from_family_number", 1
    )
    return {
        "policy_version": policy["policy_version"],
        "family_id": family_id,
        "enforced": enforced,
        "passed": all(checks.values()),
        "checks": checks,
        "observations": {
            "session_count": len(dialogue.get("sessions", [])),
            "all_write_operation_turn_distribution": _distribution(all_operation_turns),
            "critical_transition_turn_distribution": _distribution(critical_turns),
            "distinct_critical_turn_indices": sorted(set(critical_indices)),
            "max_single_critical_turn_index_ratio": round(max_ratio, 4),
            "critical_transition_session_distribution": _session_distribution(
                critical_turns
            ),
            "distinct_critical_session_indices": sorted(set(critical_sessions)),
            "max_single_critical_session_ratio": round(max_session_ratio, 4),
            "operation_counts": dict(sorted(operation_counts.items())),
            "downstream_operator_coverage": downstream_coverage,
            "transient_turns": transient_turns,
            "transient_session_opening_turns": transient_openings,
            "transient_session_opening_ratio": round(transient_opening_ratio, 4),
            "decisive_evidence_spans": spans,
            "clarification_required_count": required_clarifications,
            "no_clarification_count": negative_clarifications,
        },
        "method": (
            "Turn and session positions are deliberately authored and audited; they are "
            "not sampled with unseeded randomness. Critical transitions exclude initial "
            "ADD operations."
        ),
    }


def audit_corpus_session_patterns(
    annotations_by_family: Dict[str, Dict[str, Any]], policy: Dict[str, Any]
) -> Dict[str, Any]:
    """Detect a lifecycle skeleton copied across most authored families.

    Turn-index diversity is insufficient when every family still performs the same
    semantic transition in S4 and asks the scored question in S6.  The corpus
    signature therefore records the session numbers for MARK_UNRESOLVED, RESOLVE,
    and required clarification checkpoints.
    """
    rules = policy.get("corpus_session_pattern_diversity", {})
    minimum = rules.get("min_family_count", 4)
    max_ratio = rules.get("max_identical_pattern_ratio", 1.0)
    signatures: Dict[str, str] = {}
    for family_id, annotations in sorted(annotations_by_family.items()):
        family_match = FAMILY_NUMBER.match(family_id)
        family_number = int(family_match.group(1)) if family_match else None
        if family_number is None or family_number < policy.get("enforce_from_family_number", 1):
            continue
        operation_sessions: Dict[str, List[int]] = {"MARK_UNRESOLVED": [], "RESOLVE": []}
        for checkpoint in annotations.get("memory_deltas", []):
            for delta in checkpoint["gold_delta"]:
                if delta["op"] in operation_sessions:
                    operation_sessions[delta["op"]].extend(
                        _position(source)[0] for source in delta.get("source", [])
                    )
        trigger_sessions = [
            _position(item["user_turn_id"])[0]
            for item in annotations.get("clarification_checkpoints", [])
            if item.get("clarification_required")
        ]
        signatures[family_id] = (
            f"mark={sorted(operation_sessions['MARK_UNRESOLVED'])};"
            f"resolve={sorted(operation_sessions['RESOLVE'])};"
            f"trigger={sorted(trigger_sessions)}"
        )

    counts = Counter(signatures.values())
    observed_ratio = max(counts.values()) / len(signatures) if signatures else 1.0
    enforced = len(signatures) >= minimum
    return {
        "enforced": enforced,
        "passed": (not enforced) or observed_ratio <= max_ratio,
        "max_identical_pattern_ratio": round(observed_ratio, 4),
        "threshold": max_ratio,
        "family_signatures": signatures,
        "pattern_counts": dict(sorted(counts.items())),
    }


def audit_answer_slot_memory_coverage(
    annotations: Dict[str, Any],
    graph: Dict[str, Any],
    dialogue: Dict[str, Any],
    recent_context_limit: int,
    policy: Dict[str, Any],
) -> Dict[str, Any]:
    """How many answered slots can be answered without any memory at all?

    A slot whose current value was established in the same session, within
    `recent_context_limit` turns of the question, is still in the raw context window.
    Answering it tests reading comprehension, not retention. One such slot per family is
    expected and legitimate: the counterfactual resolution is always followed by a task
    that uses it, which is the post-clarification-update link of the capability chain.

    What must not happen is a slot whose *only* answer test is in-window, because then
    nothing in the episode ever asks the agent to remember it. Those are reported as
    `memory_blind_slots`.
    """
    rules = policy.get("answer_slot_memory_coverage", {})
    order = {
        turn["turn_id"]: (session["session_id"], index)
        for index, (session, turn) in enumerate(
            (s, t) for s in dialogue["sessions"] for t in s["turns"]
        )
    }
    units = graph["memory_units"]

    def established(slot: str, at: str) -> Optional[str]:
        latest = None
        for unit in units:
            if unit["slot"] != slot or unit["valid_from"] not in order:
                continue
            if order[unit["valid_from"]][1] > order[at][1]:
                continue
            until = unit.get("valid_until")
            if until in order and order[until][1] <= order[at][1]:
                continue
            latest = unit["valid_from"]
        return latest

    per_slot: Dict[str, List[bool]] = {}
    for checkpoint in annotations.get("clarification_checkpoints", []):
        question = checkpoint["user_turn_id"]
        if question not in order:
            continue
        for slot in checkpoint.get("expected_answer_slots") or {}:
            source = established(slot, question)
            if source is None:
                continue
            in_window = (
                order[source][0] == order[question][0]
                and order[question][1] - order[source][1] <= recent_context_limit
            )
            per_slot.setdefault(slot, []).append(in_window)

    blind = sorted(slot for slot, flags in per_slot.items() if flags and all(flags))
    allowed = rules.get("max_memory_blind_slots_per_family", 1)
    return {
        "answered_slots": len(per_slot),
        "in_context_instances": sum(sum(f) for f in per_slot.values()),
        "total_instances": sum(len(f) for f in per_slot.values()),
        "memory_blind_slots": blind,
        "threshold": allowed,
        "passed": len(blind) <= allowed,
    }
