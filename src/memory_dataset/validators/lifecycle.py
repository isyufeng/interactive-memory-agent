"""Steps 6-9 annotation validation: candidates, deltas, states, branches, variants."""

from typing import Any, Dict, List, Optional

from .graph import declared_slots
from ..response_match import audit_reference_replies
from ..vocabulary import LIVE_BUCKETS
from .replay import replay_errors


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else [value]


def flatten_state_memory_ids(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value.startswith("m_") else []
    if isinstance(value, list):
        return [item for nested in value for item in flatten_state_memory_ids(nested)]
    if isinstance(value, dict):
        return [item for nested in value.values() for item in flatten_state_memory_ids(nested)]
    return []


def validate_lifecycle_annotations(
    annotations: Dict[str, Any], dialogue: Dict[str, Any], graph: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate generic step 6-9 annotations and cross-file references."""
    errors: List[str] = []
    warnings: List[str] = []
    slots = declared_slots(graph)
    slot_lookup = {slot.lower(): slot for slot in slots}

    def check_slot(slot: Optional[str], where: str) -> None:
        if slot and slot not in slots:
            errors.append(f"{where}: undeclared slot {slot}")

    turns = {
        turn["turn_id"]: turn
        for session in dialogue["sessions"]
        for turn in session["turns"]
    }
    user_turns = {turn_id for turn_id, turn in turns.items() if turn["speaker"] == "user"}
    memory_ids = {unit["memory_id"] for unit in graph["memory_units"]}
    if annotations.get("family_id") != dialogue.get("family_id"):
        errors.append("annotation/dialogue family IDs differ")

    candidate_rows = annotations.get("candidate_memory_turns", [])
    annotated_turns = {row["turn_id"] for row in candidate_rows}
    if annotated_turns != user_turns:
        errors.append(
            f"step 6 must cover every user turn; missing={sorted(user_turns-annotated_turns)}, "
            f"extra={sorted(annotated_turns-user_turns)}"
        )
    candidate_ids = []
    allowed_storage = {"must_store", "optional_store", "must_not_store"}
    allowed_ops = {"ADD", "CONFIRM", "UPDATE", "SUPERSEDE", "MARK_UNRESOLVED", "RESOLVE", "RETRACT", "EXPIRE", "NOOP"}
    for row in candidate_rows:
        for candidate in row.get("candidates", []):
            candidate_id = candidate["candidate_id"]
            candidate_ids.append(candidate_id)
            label = candidate.get("storage_label")
            operation = candidate.get("gold_operation")
            if label not in allowed_storage:
                errors.append(f"{candidate_id}: invalid storage label")
            if operation not in allowed_ops:
                errors.append(f"{candidate_id}: invalid gold operation")
            linked = candidate.get("memory_id")
            if linked and linked not in memory_ids:
                errors.append(f"{candidate_id}: missing memory {linked}")
            # A turn cannot be simultaneously unwritable and a write instruction.
            if label == "must_not_store" and operation != "NOOP":
                errors.append(f"{candidate_id}: must_not_store paired with {operation}")
            if label == "must_not_store" and linked:
                errors.append(f"{candidate_id}: must_not_store links memory {linked}")
            if label == "must_store" and operation == "NOOP":
                errors.append(f"{candidate_id}: must_store paired with NOOP")
            if label == "must_store" and not linked:
                warnings.append(
                    f"{candidate_id}: must_store without memory_id, so the write cannot be "
                    "scored against a memory unit"
                )
            # Distractor turns legitimately describe ad-hoc facts, so only candidates
            # destined for long-term memory are held to the declared slot vocabulary.
            entity, attribute = candidate.get("entity"), candidate.get("attribute")
            if entity and attribute:
                composed = f"{entity}.{attribute}"
                canonical = slot_lookup.get(composed.lower())
                if canonical is None:
                    if label == "must_store":
                        warnings.append(
                            f"{candidate_id}: must_store target {composed} is not a declared slot"
                        )
                elif canonical != composed:
                    warnings.append(
                        f"{candidate_id}: {composed} differs in case from declared slot {canonical}"
                    )
                if linked and linked in memory_ids:
                    unit_slot = next(
                        unit["slot"] for unit in graph["memory_units"] if unit["memory_id"] == linked
                    )
                    # A refinement may be stored as its own addressable memory or folded
                    # into a unit held in its canonical slot.
                    refinement = graph.get("slot_refinements", {}).get(composed, {})
                    accepted_slots = {composed.lower()}
                    if refinement.get("canonical_slot"):
                        accepted_slots.add(refinement["canonical_slot"].lower())
                    if unit_slot.lower() not in accepted_slots:
                        warnings.append(
                            f"{candidate_id}: targets {composed} but links {linked} in slot {unit_slot}"
                        )
                    # Reference checks only prove the id exists. A candidate naming a
                    # different value than the unit it links to leaves the two artifacts
                    # disagreeing about one memory, which state-level scoring fails on.
                    unit_value = next(
                        unit["value"]
                        for unit in graph["memory_units"]
                        if unit["memory_id"] == linked
                    )
                    if candidate.get("value") is not None and candidate["value"] != unit_value:
                        errors.append(
                            f"{candidate_id}: value {candidate['value']!r} disagrees with "
                            f"{linked} value {unit_value!r}"
                        )
    if len(candidate_ids) != len(set(candidate_ids)):
        errors.append("duplicate candidate_id")

    graph_must_not_store_turns = set(graph.get("must_not_store_turns", []))
    step6_must_not_store_turns = {
        row["turn_id"]
        for row in candidate_rows
        if row.get("candidates")
        and all(
            candidate.get("storage_label") == "must_not_store"
            for candidate in row["candidates"]
        )
    }
    if graph_must_not_store_turns != step6_must_not_store_turns:
        errors.append(
            "must_not_store turns differ between graph and step 6; "
            f"missing_from_graph={sorted(step6_must_not_store_turns-graph_must_not_store_turns)}, "
            f"extra_in_graph={sorted(graph_must_not_store_turns-step6_must_not_store_turns)}"
        )

    delta_checkpoints = []
    for row in annotations.get("memory_deltas", []):
        delta_checkpoints.append(row["checkpoint"])
        for delta in row["gold_delta"]:
            check_slot(delta.get("target"), f'{row["checkpoint"]} delta')
            for source in delta.get("source", []):
                if source not in turns:
                    errors.append(f'{row["checkpoint"]}: missing source turn {source}')
            referenced = []
            for key in ("old_memory_id", "new_memory_id"):
                if delta.get(key):
                    referenced.append(delta[key])
            referenced.extend(delta.get("old_memory_ids", []))
            for memory_id in referenced:
                if memory_id not in memory_ids:
                    errors.append(f'{row["checkpoint"]}: missing memory {memory_id}')
    if len(delta_checkpoints) != len(set(delta_checkpoints)):
        errors.append("duplicate delta checkpoint")

    deltas = [
        delta
        for checkpoint in annotations.get("memory_deltas", [])
        for delta in checkpoint["gold_delta"]
    ]
    units_by_id = {unit["memory_id"]: unit for unit in graph["memory_units"]}
    for row in candidate_rows:
        turn_id = row["turn_id"]
        for candidate in row.get("candidates", []):
            if candidate.get("storage_label") != "must_store":
                continue
            memory_id = candidate.get("memory_id")
            unit = units_by_id.get(memory_id)
            if unit and unit.get("valid_from") == turn_id and not any(
                memory_id == delta.get("new_memory_id") and turn_id in delta.get("source", [])
                for delta in deltas
            ):
                errors.append(
                    f'{candidate["candidate_id"]}: introduces {memory_id} at {turn_id} '
                    "but no matching delta exists"
                )
            if candidate.get("gold_operation") == "UPDATE" and not any(
                turn_id in delta.get("source", [])
                and memory_id in (
                    [delta.get("new_memory_id"), delta.get("old_memory_id")]
                    + delta.get("old_memory_ids", [])
                )
                for delta in deltas
            ):
                errors.append(
                    f'{candidate["candidate_id"]}: UPDATE at {turn_id} has no matching delta'
                )
            if (
                candidate.get("gold_operation") == "CONFIRM"
                and unit
                and unit.get("valid_from") == turn_id
            ):
                replaced_values = [
                    units_by_id[old_id].get("value")
                    for old_id in unit.get("supersedes", [])
                    if old_id in units_by_id
                ]
                if any(value != unit.get("value") for value in replaced_values):
                    errors.append(
                        f'{candidate["candidate_id"]}: CONFIRM changes the stored value; '
                        "use SUPERSEDE"
                    )

    for delta in deltas:
        if delta.get("op") != "CONFIRM" or not delta.get("new_memory_id"):
            continue
        old_ids = [item for item in [delta.get("old_memory_id")] if item]
        old_ids += delta.get("old_memory_ids", [])
        new_unit = units_by_id.get(delta["new_memory_id"])
        if new_unit and any(
            units_by_id[old_id].get("value") != new_unit.get("value")
            for old_id in old_ids
            if old_id in units_by_id
        ):
            errors.append(
                f'{delta["new_memory_id"]}: CONFIRM delta changes the stored value; use SUPERSEDE'
            )

    # `retirement` is what replay reads; `op` is the diagnostic label. They are authored
    # separately, so nothing else stops a RETRACT from silently landing in `superseded`.
    for delta in deltas:
        purging = delta.get("op") in {"RETRACT", "EXPIRE"}
        declared = delta.get("retirement")
        if purging and declared != "retracted":
            errors.append(
                f'{delta.get("op")} on {delta.get("target")}: purging operations must '
                'declare retirement: retracted'
            )
        if not purging and declared == "retracted":
            errors.append(
                f'{delta.get("op")} on {delta.get("target")}: retirement: retracted is '
                "only valid for RETRACT/EXPIRE"
            )

    state_checkpoints = []
    for state in annotations.get("gold_states", []):
        state_checkpoints.append(state["checkpoint"])
        if state["after_turn_id"] not in turns:
            errors.append(f'{state["checkpoint"]}: missing position turn')
        referenced = set(flatten_state_memory_ids(state))
        if not referenced <= memory_ids:
            errors.append(f'{state["checkpoint"]}: missing memories {sorted(referenced-memory_ids)}')
        for bucket in LIVE_BUCKETS:
            for slot in (state.get(bucket) or {}):
                check_slot(slot, f'{state["checkpoint"]}.{bucket}')
    if len(state_checkpoints) != len(set(state_checkpoints)):
        errors.append("duplicate gold-state checkpoint")

    # Step 3 checkpoints and step 7 snapshots are separate namespaces; wherever they
    # describe the same position they must describe the same state.
    states_by_position = {state["after_turn_id"]: state for state in annotations.get("gold_states", [])}
    for checkpoint in graph.get("checkpoints", []):
        state = states_by_position.get(checkpoint.get("after_turn_id"))
        if state is None:
            continue
        pair = (checkpoint["checkpoint_id"], state["checkpoint"])
        for bucket, key in (("active_memory_ids", "active"), ("tentative_memory_ids", "tentative")):
            listed = set(checkpoint.get(bucket, []))
            golden = set(flatten_state_memory_ids(state.get(key) or {}))
            if listed != golden:
                errors.append(
                    f"{pair[0]} and {pair[1]} share position {state['after_turn_id']} but "
                    f"{key} differs: graph={sorted(listed)} gold={sorted(golden)}"
                )
        if set(checkpoint.get("unresolved_slots", [])) != set(state.get("unresolved") or {}):
            errors.append(
                f"{pair[0]} and {pair[1]} share position {state['after_turn_id']} but "
                "unresolved slots differ"
            )

    # A turn may carry more than one checkpoint ("do not clarify here, but recall these
    # slots"), but the agent emits one dialogue act per turn, so they must agree on it.
    # Disagreement used to be resolved silently by whichever came last in the file.
    acts_by_turn: Dict[str, Dict[str, str]] = {}
    for checkpoint in annotations.get("clarification_checkpoints", []):
        turn_id = checkpoint["user_turn_id"]
        act = checkpoint["gold_dialogue_act"]
        seen = acts_by_turn.setdefault(turn_id, {})
        seen[checkpoint["checkpoint_id"]] = act
        if len(set(seen.values())) > 1:
            errors.append(
                f"{turn_id}: checkpoints disagree on gold_dialogue_act "
                f"({sorted(seen.items())}); one turn has one act"
            )

    # The episode's own reply to a checkpoint is a known-correct
    # response, so it is the only fixture that can tell us whether the answer gold is
    # deterministically checkable at all. A slot the matcher cannot find there would
    # penalise a correct agent, so this is an error, not a warning.
    errors.extend(audit_reference_replies(annotations, dialogue))

    clarification_ids = []
    required_count = 0
    negative_count = 0
    for checkpoint in annotations.get("clarification_checkpoints", []):
        clarification_ids.append(checkpoint["checkpoint_id"])
        turn = turns.get(checkpoint["user_turn_id"])
        if not turn or turn["speaker"] != "user":
            errors.append(f'{checkpoint["checkpoint_id"]}: trigger is not a user turn')
        for slot in checkpoint.get("required_slots", []) or []:
            check_slot(slot, f'{checkpoint["checkpoint_id"]}.required_slots')
        for slot in checkpoint.get("accepted_targets", []) or []:
            check_slot(slot, f'{checkpoint["checkpoint_id"]}.accepted_targets')
        for name, branch in (checkpoint.get("branches") or {}).items():
            condition = branch.get("condition", {})
            for key in ("target_intersects", "target_disjoint"):
                for slot in condition.get(key, []) or []:
                    check_slot(slot, f'{checkpoint["checkpoint_id"]}.{name}.{key}')
        if checkpoint["clarification_required"]:
            required_count += 1
            if checkpoint.get("gold_dialogue_act") != "ASK_CLARIFICATION":
                errors.append(f'{checkpoint["checkpoint_id"]}: required checkpoint must ask')
            if not checkpoint.get("required_slots") or not checkpoint.get("branches"):
                errors.append(f'{checkpoint["checkpoint_id"]}: missing slot or deterministic branch')
        else:
            negative_count += 1
            if checkpoint.get("gold_dialogue_act") != "RESPOND":
                errors.append(f'{checkpoint["checkpoint_id"]}: negative checkpoint must respond')
    if len(clarification_ids) != len(set(clarification_ids)):
        errors.append("duplicate clarification checkpoint")
    if required_count < 1 or negative_count < 1:
        errors.append("step 8 requires both clarification-positive and negative checkpoints")

    # Step 10: operation-level gold must reconstruct state-level gold.
    errors.extend(
        replay_errors(
            graph["memory_units"],
            annotations.get("memory_deltas", []),
            annotations.get("gold_states", []),
            "base",
        )
    )

    family = annotations.get("counterfactual_family", {})
    variants = family.get("variants", [])
    if len(variants) < 2:
        errors.append("step 9 requires at least two counterfactual variants")
    variant_ids = {variant["variant_id"] for variant in variants}
    if family.get("base_variant_id") not in variant_ids:
        errors.append("counterfactual base_variant_id is missing from variants")
    trigger_id = family.get("trigger_turn_id")
    if trigger_id not in turns or turns.get(trigger_id, {}).get("text") != family.get("invariant_query_text"):
        errors.append("counterfactual trigger text differs from base dialogue")
    allowed_changes = set(family.get("allowed_changed_turn_ids", []))
    for variant in variants:
        unexpected = set(variant.get("turn_replacements", {})) - allowed_changes
        if unexpected:
            errors.append(f'{variant["variant_id"]}: changes forbidden turns {sorted(unexpected)}')
        where = f'variant {variant["variant_id"]}'
        for slot in variant.get("required_slots", []) or []:
            check_slot(slot, f"{where}.required_slots")
        for slot in variant.get("gold_state_at_trigger", {}) or {}:
            check_slot(slot, f"{where}.gold_state_at_trigger")
        answer_slots = variant.get("expected_answer_slots", {}) or {}
        for slot, values in answer_slots.items():
            check_slot(slot, f"{where}.expected_answer_slots")
            # An answer keyed by a refinement must be drawn from its canonical slot value.
            refinement = graph.get("slot_refinements", {}).get(slot)
            canonical = (refinement or {}).get("canonical_slot")
            gold = (variant.get("gold_state_at_trigger", {}) or {}).get(canonical, {})
            available = gold.get("value") if isinstance(gold, dict) else None
            if canonical and isinstance(available, list):
                extra = [value for value in _as_list(values) if value not in available]
                if extra:
                    errors.append(
                        f"{where}.expected_answer_slots[{slot}]: {extra} not present in "
                        f"{canonical} value at trigger"
                    )

    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "statistics": {
            "annotated_user_turns": len(annotated_turns),
            "candidate_memories": len(candidate_ids),
            "memory_delta_checkpoints": len(delta_checkpoints),
            "gold_state_checkpoints": len(state_checkpoints),
            "clarification_required_checkpoints": required_count,
            "no_clarification_checkpoints": negative_count,
            "counterfactual_variants": len(variants),
        },
    }
