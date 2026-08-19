"""Memory graph, provenance, turn reference and plan alignment checks."""

import re
from collections.abc import Iterable
from typing import Any, Dict, List, Optional

from ..vocabulary import BRANCH_TURN_PATTERN, TURN_PATTERN


def declared_slots(graph: Dict[str, Any]) -> set:
    """Slot vocabulary: canonical slots plus explicitly declared refinements."""
    return {unit["slot"] for unit in graph["memory_units"]} | set(graph.get("slot_refinements", {}))


def _turn_position(turn_id: str) -> Optional[tuple]:
    match = TURN_PATTERN.match(turn_id or "")
    return (int(match.group(1)), int(match.group(2))) if match else None


def _covers(unit: Dict[str, Any], position: tuple) -> bool:
    """Whether a unit's validity window covers a checkpoint position."""
    start = _turn_position(unit["valid_from"])
    end = _turn_position(unit.get("valid_until") or "")
    if start is None:
        return False
    return start <= position and (end is None or end > position)


def validate_turn_references(
    units: Iterable[Dict[str, Any]], turn_ids: set, label: str
) -> List[str]:
    """Every turn reference must be a real turn or a branch anchored to a real turn."""
    errors = []
    for unit in units:
        provenance = unit.get("provenance", {})
        refs = [
            ("source_turns", unit.get("source_turns", [])),
            ("episode_evidence_turns", provenance.get("episode_evidence_turns", [])),
            ("valid_from", [unit["valid_from"]] if unit.get("valid_from") else []),
            ("valid_until", [unit["valid_until"]] if unit.get("valid_until") else []),
        ]
        for field, values in refs:
            for value in values:
                anchored = BRANCH_TURN_PATTERN.match(value)
                resolved = anchored.group(1) if anchored else value
                if resolved not in turn_ids:
                    errors.append(f'{label}: {unit["memory_id"]}.{field} cites unknown turn {value}')
    return errors


def validate_episode_evidence_keywords(
    units: Iterable[Dict[str, Any]],
    dialogue: Dict[str, Any],
    label: str = "graph",
    additional_turns: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Check each unit's authored lexical anchors against its cited dialogue turns.

    Keywords are source-surface phrases chosen per memory unit. They make lexical
    grounding machine-checkable while leaving semantic entailment to human review.
    Branch-only evidence is skipped because its hypothetical turn is not in the base
    dialogue.
    """
    turns = {
        turn["turn_id"]: turn["text"]
        for session in dialogue["sessions"]
        for turn in session["turns"]
    }
    turns.update(additional_turns or {})
    errors = []
    for unit in units:
        evidence_turns = unit.get("source_turns", [])
        keywords = unit.get("provenance", {}).get("episode_evidence_keywords", [])
        if not keywords:
            errors.append(f'{label}: {unit["memory_id"]} has no episode evidence keywords')
            continue
        if not evidence_turns:
            continue
        if any(turn_id not in turns for turn_id in evidence_turns):
            continue
        evidence = " ".join(turns[turn_id] for turn_id in evidence_turns)
        evidence = re.sub(r"\s+", " ", evidence).casefold()
        missing = [keyword for keyword in keywords if keyword.casefold() not in evidence]
        if missing:
            errors.append(
                f'{label}: {unit["memory_id"]} evidence keywords {missing} are absent '
                f'from cited turns {evidence_turns}'
            )
    return errors


def validate_memory_graph(graph: Dict[str, Any]) -> None:
    ids = {unit["memory_id"] for unit in graph["memory_units"]}
    if len(ids) != len(graph["memory_units"]):
        raise ValueError("duplicate memory_id")
    units = {unit["memory_id"]: unit for unit in graph["memory_units"]}
    for unit in graph["memory_units"]:
        if not unit.get("source_turns"):
            raise ValueError(f'{unit["memory_id"]} has no episode evidence turn')
        # The slot is the addressable name; entity and attribute must compose to it,
        # or annotations keyed either way silently disagree.
        composed = f'{unit["entity"]}.{unit["attribute"]}'
        if composed != unit["slot"]:
            raise ValueError(
                f'{unit["memory_id"]} composes to {composed} but declares slot {unit["slot"]}'
            )
        for related in unit.get("supersedes", []) + unit.get("superseded_by", []):
            if related not in ids:
                raise ValueError(f'{unit["memory_id"]} refers to missing memory {related}')
        # Supersede links must be declared from both ends, or replay and state
        # reconstruction disagree about which value is still live.
        for related in unit.get("supersedes", []):
            if unit["memory_id"] not in units[related].get("superseded_by", []):
                raise ValueError(
                    f'{unit["memory_id"]} supersedes {related}, '
                    f"but {related} does not record superseded_by"
                )
        for related in unit.get("superseded_by", []):
            if unit["memory_id"] not in units[related].get("supersedes", []):
                raise ValueError(
                    f'{unit["memory_id"]} is superseded by {related}, '
                    f"but {related} does not record supersedes"
                )
        provenance = unit.get("provenance", {})
        if provenance.get("episode_evidence_turns") != unit["source_turns"]:
            raise ValueError(f'{unit["memory_id"]} episode evidence differs from source_turns')
        kind = provenance.get("derivation_type")
        original = provenance.get("original_source_turn_refs", [])
        if kind == "adapted_from_source":
            if not original or provenance.get("source_supported") is not True:
                raise ValueError(f'{unit["memory_id"]} lacks direct source support')
        elif kind == "newly_designed":
            if original or provenance.get("source_supported") is not False:
                raise ValueError(f'{unit["memory_id"]} incorrectly claims source support')
            if not provenance.get("design_reason"):
                raise ValueError(f'{unit["memory_id"]} lacks design_reason')
        else:
            raise ValueError(f'{unit["memory_id"]} has invalid derivation_type')
    for checkpoint in graph.get("checkpoints", []):
        active_ids = checkpoint.get("active_memory_ids", [])
        if not set(active_ids) <= ids:
            raise ValueError(f'{checkpoint["checkpoint_id"]} cites missing memories')
        active_slots = [
            unit["slot"] for unit in graph["memory_units"] if unit["memory_id"] in active_ids
        ]
        if len(active_slots) != len(set(active_slots)):
            raise ValueError(f'{checkpoint["checkpoint_id"]} has multiple active values per slot')
        tentative_ids = checkpoint.get("tentative_memory_ids", [])
        if not set(tentative_ids) <= ids:
            raise ValueError(f'{checkpoint["checkpoint_id"]} cites missing tentative memories')
        # A positioned checkpoint must agree with every unit's validity window in
        # both directions, so a stale or omitted membership cannot pass silently.
        position = _turn_position(checkpoint.get("after_turn_id") or "")
        if position is None:
            continue
        for bucket, status in (("active_memory_ids", "confirmed"), ("tentative_memory_ids", "tentative")):
            listed = set(checkpoint.get(bucket, []))
            implied = {
                unit["memory_id"]
                for unit in graph["memory_units"]
                if unit["status"] == status and _covers(unit, position)
            }
            if listed != implied:
                raise ValueError(
                    f'{checkpoint["checkpoint_id"]} {bucket} disagrees with validity windows: '
                    f"listed={sorted(listed)} implied={sorted(implied)}"
                )
        unresolved = {
            unit["slot"]
            for unit in graph["memory_units"]
            if unit["status"] == "unresolved" and _covers(unit, position)
        }
        if set(checkpoint.get("unresolved_slots", [])) != unresolved:
            raise ValueError(
                f'{checkpoint["checkpoint_id"]} unresolved_slots disagree with validity windows: '
                f'listed={sorted(checkpoint.get("unresolved_slots", []))} implied={sorted(unresolved)}'
            )


def validate_plan_alignment(scenario: Dict[str, Any], plan: Dict[str, Any]) -> None:
    outlines = {item["session_id"]: item for item in scenario["planned_sessions"]}
    details = {item["session_id"]: item for item in plan["sessions"]}
    if set(outlines) != set(details):
        raise ValueError("step 2/4 session IDs differ")
    for session_id in outlines:
        if outlines[session_id]["purpose"] != details[session_id]["purpose"]:
            raise ValueError(f"S{session_id} purpose differs between step 2 and step 4")
        if not outlines[session_id].get("facts_revealed"):
            raise ValueError(f"S{session_id} has no facts_revealed")
        if not details[session_id].get("must_include") or not details[session_id].get("operations"):
            raise ValueError(f"S{session_id} lacks execution constraints")


def validate_original_source_refs(graph: Dict[str, Any], normalized: Dict[str, Any]) -> None:
    available = {
        turn["source_turn_ref"]
        for session in normalized["sessions"]
        for turn in session["turns"]
    }
    for unit in graph["memory_units"]:
        provenance = unit["provenance"]
        refs = provenance.get("original_source_turn_refs", []) + provenance.get(
            "inspiration_source_turn_refs", []
        )
        missing = sorted(set(refs) - available)
        if missing:
            raise ValueError(f'{unit["memory_id"]} cites missing original turns: {missing}')
