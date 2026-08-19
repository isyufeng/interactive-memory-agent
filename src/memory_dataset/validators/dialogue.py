"""Structural and cross-artifact validation of generated dialogue."""

from typing import Any, Dict, List


def validate_dialogue(
    dialogue: Dict[str, Any], graph: Dict[str, Any], plan: Dict[str, Any]
) -> Dict[str, Any]:
    """Generic structural and cross-artifact validation; no family-specific keywords."""
    errors: List[str] = []
    planned = {item["session_id"]: item for item in plan["sessions"]}
    actual = {item["session_id"]: item for item in dialogue["sessions"]}
    if set(planned) != set(actual):
        errors.append("dialogue/session_plan session IDs differ")
    turn_ids = set()
    for session_id, session in actual.items():
        turns = session["turns"]
        planned_date = planned.get(session_id, {}).get("date")
        if planned_date and session.get("date") != planned_date:
            errors.append(
                f"S{session_id}: date {session.get('date')} differs from plan {planned_date}"
            )
        style_range = planned.get(session_id, {}).get("style", {}).get("turn_count")
        if style_range:
            low, high = (int(value) for value in str(style_range).split("-"))
            if not low <= len(turns) <= high:
                errors.append(f"S{session_id}: turn count outside {style_range}")
        for number, turn in enumerate(turns, start=1):
            expected_id = f"S{session_id}T{number}"
            expected_speaker = "user" if number % 2 else "assistant"
            if turn.get("turn_id") != expected_id:
                errors.append(f"S{session_id}: expected {expected_id}")
            if turn.get("speaker") != expected_speaker:
                errors.append(f"{expected_id}: expected {expected_speaker}")
            if turn.get("turn_id") in turn_ids:
                errors.append(f"duplicate turn ID: {turn.get('turn_id')}")
            turn_ids.add(turn.get("turn_id"))
            lowered = turn.get("text", "").lower()
            if any(term in lowered for term in ("please remember", "future question", "benchmark")):
                errors.append(f"{expected_id}: evaluation-oriented language")
    missing_evidence = sorted(
        source
        for unit in graph["memory_units"]
        for source in unit["provenance"]["episode_evidence_turns"]
        if source not in turn_ids
    )
    if missing_evidence:
        errors.append(f"missing episode evidence turns: {missing_evidence}")
    return {
        "passed": not errors,
        "errors": errors,
        "session_count": len(actual),
        "turn_count": sum(len(session["turns"]) for session in actual.values()),
        "checks": [
            "dynamic session set", "plan-specific turn ranges", "turn IDs", "speaker alternation",
            "duplicate IDs", "session dates", "evaluation language",
            "memory evidence alignment",
        ],
        "human_review_required": [
            "semantic must-include coverage", "future-fact leakage", "lifecycle expression",
            "persona consistency", "dialogue naturalness",
        ],
    }

