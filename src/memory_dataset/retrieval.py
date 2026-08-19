"""Derive per-turn retrieval gold from artifacts that already exist.

Without this, the whole retrieval metric family is uncomputable: nothing said which
memories a correct agent should have fetched at a given turn.

It is derived rather than authored. The memory graph already knows which units are
live at each turn (`valid_from` / `valid_until`), and step 8 already declares which
slots a checkpoint depends on (`required_slots`). Their intersection *is* the answer,
so authoring it again would only create a second thing to keep in sync.

Two sets come out of it:

    required   units live in a required slot at that turn — must be retrieved
    stale      units in the same slots already superseded — retrieving one is a
               retrieval-side lifecycle failure, not merely a miss

Values travel alongside memory ids because an agent never learns gold ids; the scorer
compares by (slot, value).
"""

from typing import Any, Dict, List

from .vocabulary import turn_anchor


def _turn_order(dialogue: Dict[str, Any]) -> Dict[str, int]:
    order: Dict[str, int] = {}
    for session in dialogue["sessions"]:
        for turn in session["turns"]:
            order[turn["turn_id"]] = len(order)
    return order


def _position(turn_id: str, order: Dict[str, int]) -> int:
    """Branch turns are anchored on a real turn, e.g. S5T3_BRANCH_CORRECT."""
    if turn_id in order:
        return order[turn_id]
    return order.get(turn_anchor(turn_id), len(order))


def derive_retrieval_gold(
    graph: Dict[str, Any], branches: Dict[str, Any], dialogue: Dict[str, Any]
) -> Dict[str, Any]:
    order = _turn_order(dialogue)
    rows: List[Dict[str, Any]] = []

    for checkpoint in branches.get("checkpoints", []):
        required_slots = checkpoint.get("required_slots") or []
        if not required_slots:
            # Nothing is required, so there is nothing to retrieve and nothing to score.
            continue
        turn_id = checkpoint["user_turn_id"]
        at = _position(turn_id, order)
        required, stale = [], []
        for unit in graph["memory_units"]:
            if unit["slot"] not in required_slots:
                continue
            starts = _position(unit["valid_from"], order)
            ends = _position(unit["valid_until"], order) if unit.get("valid_until") else None
            entry = {
                "memory_id": unit["memory_id"],
                "slot": unit["slot"],
                "value": unit["value"],
                "status": unit["status"],
                "evidence_turns": list(unit.get("source_turns", [])),
            }
            if starts <= at and (ends is None or at < ends):
                required.append(entry)
            elif ends is not None and ends <= at:
                stale.append(entry)
        rows.append(
            {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "turn_id": turn_id,
                "required_slots": list(required_slots),
                "required": required,
                "stale_distractors": stale,
                "evidence_turns": sorted(
                    {t for item in required for t in item["evidence_turns"]}
                ),
            }
        )

    return {
        "family_id": graph["family_id"],
        "derivation": (
            "required = units live in a required slot at the turn; "
            "stale_distractors = units in those slots already superseded"
        ),
        "review_status": "pending_human_review",
        "checkpoints": rows,
    }
