"""Counterfactual isolation and per-variant scoring bundle validation."""

from typing import Any, Dict, List, Optional

from .graph import (
    validate_episode_evidence_keywords,
    validate_memory_graph,
    validate_turn_references,
)
from .lifecycle import flatten_state_memory_ids
from .replay import replay_errors


def validate_counterfactual_outputs(
    base_dialogue: Dict[str, Any], annotations: Dict[str, Any], variants: Dict[str, Dict[str, Any]]
) -> List[str]:
    family = annotations["counterfactual_family"]
    allowed = set(family["allowed_changed_turn_ids"])
    trigger_id = family["trigger_turn_id"]
    base_turns = {
        turn["turn_id"]: turn["text"]
        for session in base_dialogue["sessions"]
        for turn in session["turns"]
    }
    errors = []
    expected_acts = set()
    reference_turn_ids: Optional[set] = None
    for variant_id, episode in variants.items():
        turns = {
            turn["turn_id"]: turn["text"]
            for session in episode["sessions"]
            for turn in session["turns"]
        }
        if reference_turn_ids is None:
            reference_turn_ids = set(turns)
        elif set(turns) != reference_turn_ids:
            errors.append(f"variant {variant_id}: prefix turn set differs")
        if turns.get(trigger_id) != family["invariant_query_text"]:
            errors.append(f"variant {variant_id}: trigger query changed")
        changed = {turn_id for turn_id, text in turns.items() if base_turns.get(turn_id) != text}
        if not changed <= allowed:
            errors.append(f"variant {variant_id}: unexpected diffs {sorted(changed-allowed)}")
        metadata = episode["counterfactual_metadata"]
        expected_acts.add(metadata["expected_act"])
        if not metadata.get("gold_state_at_trigger"):
            errors.append(f"variant {variant_id}: missing trigger gold state")
    if len(expected_acts) < 2:
        errors.append("counterfactual family does not change expected behavior")
    return errors



def validate_variant_annotation_bundle(
    bundle: Dict[str, Any], episode: Dict[str, Any], base_turn_ids: Optional[set] = None
) -> Dict[str, Any]:
    errors = []
    turns = {
        turn["turn_id"]: turn
        for session in episode["sessions"]
        for turn in session["turns"]
    }
    # Variant-added and overridden units never passed through the base graph checks.
    try:
        validate_memory_graph({"memory_units": bundle["memory_units"], "checkpoints": []})
    except ValueError as exc:
        errors.append(f"variant memory units invalid: {exc}")
    # Branch turns live past the truncated prefix, so resolve them against the full episode.
    errors.extend(
        validate_turn_references(
            bundle["memory_units"], base_turn_ids or set(turns), bundle["variant_id"]
        )
    )
    branch_turns = {
        reply["turn_id"]: reply["text"]
        for checkpoint in bundle["clarification_checkpoints"]
        for branch in checkpoint.get("branches", {}).values()
        for reply in [branch.get("next_user_turn", {})]
        if reply.get("turn_id")
    }
    errors.extend(
        validate_episode_evidence_keywords(
            bundle["memory_units"],
            episode,
            bundle["variant_id"],
            additional_turns=branch_turns,
        )
    )
    user_turns = {turn_id for turn_id, turn in turns.items() if turn["speaker"] == "user"}
    candidate_turns = {row["turn_id"] for row in bundle["candidate_memory_turns"]}
    if candidate_turns != user_turns:
        errors.append(
            f"candidate coverage differs: missing={sorted(user_turns-candidate_turns)}, "
            f"extra={sorted(candidate_turns-user_turns)}"
        )
    memory_ids = {unit["memory_id"] for unit in bundle["memory_units"]}
    for row in bundle["candidate_memory_turns"]:
        for candidate in row.get("candidates", []):
            linked = candidate.get("memory_id")
            if linked and linked not in memory_ids:
                errors.append(f'{candidate["candidate_id"]}: missing memory {linked}')
    for row in bundle["memory_deltas"]:
        for delta in row["gold_delta"]:
            for source in delta.get("source", []):
                if source not in turns:
                    errors.append(f'{row["checkpoint"]}: invisible source {source}')
            refs = [delta.get("old_memory_id"), delta.get("new_memory_id")]
            refs += delta.get("old_memory_ids", [])
            for memory_id in filter(None, refs):
                if memory_id not in memory_ids:
                    errors.append(f'{row["checkpoint"]}: missing memory {memory_id}')
    for state in bundle["gold_states"]:
        if state["after_turn_id"] not in turns:
            errors.append(f'{state["checkpoint"]}: invisible position')
        missing = set(flatten_state_memory_ids(state)) - memory_ids
        if missing:
            errors.append(f'{state["checkpoint"]}: missing memories {sorted(missing)}')
    errors.extend(
        replay_errors(
            bundle["memory_units"], bundle["memory_deltas"], bundle["gold_states"],
            bundle["variant_id"],
        )
    )
    trigger_checkpoints = [
        item
        for item in bundle["clarification_checkpoints"]
        if item["user_turn_id"] == bundle["trigger_turn_id"]
    ]
    if len(trigger_checkpoints) != 1:
        errors.append("variant must have exactly one trigger checkpoint")
    elif trigger_checkpoints[0]["gold_dialogue_act"] != bundle["expected_act"]:
        errors.append("trigger checkpoint act differs from variant expected_act")
    for checkpoint in bundle["clarification_checkpoints"]:
        for branch in checkpoint.get("branches", {}).values():
            memory_id = branch.get("resulting_delta", {}).get("new_memory_id")
            if memory_id and memory_id not in memory_ids:
                errors.append(f'{checkpoint["checkpoint_id"]}: branch missing memory {memory_id}')
    return {
        "passed": not errors,
        "errors": errors,
        "statistics": {
            "user_turns": len(user_turns),
            "candidate_memories": sum(len(row.get("candidates", [])) for row in bundle["candidate_memory_turns"]),
            "memory_units": len(memory_ids),
            "memory_delta_checkpoints": len(bundle["memory_deltas"]),
            "gold_state_checkpoints": len(bundle["gold_states"]),
            "clarification_checkpoints": len(bundle["clarification_checkpoints"]),
        },
    }
