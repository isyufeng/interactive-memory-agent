"""Build counterfactual episodes and derive their annotation bundles."""

from copy import deepcopy
from typing import Any, Dict, List


def build_counterfactual_variants(
    dialogue: Dict[str, Any], annotations: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Apply spec-defined local patches and retain history only through the invariant query."""
    family = annotations["counterfactual_family"]
    trigger_id = family["trigger_turn_id"]
    results = {}
    for variant in family["variants"]:
        value = deepcopy(dialogue)
        replacements = variant.get("turn_replacements", {})
        prefix_sessions = []
        reached_trigger = False
        for session in value["sessions"]:
            prefix_turns = []
            for turn in session["turns"]:
                if turn["turn_id"] in replacements:
                    turn["text"] = replacements[turn["turn_id"]]
                    turn["derivation"] = "counterfactual_rewrite"
                prefix_turns.append(turn)
                if turn["turn_id"] == trigger_id:
                    reached_trigger = True
                    break
            if prefix_turns:
                session["turns"] = prefix_turns
                prefix_sessions.append(session)
            if reached_trigger:
                break
        value["sessions"] = prefix_sessions
        value["episode_id"] = variant["episode_id"]
        value["counterfactual_metadata"] = {
            "family_id": annotations["family_id"],
            "counterfactual_variable": family["counterfactual_variable"],
            "condition": variant["condition"],
            "expected_act": variant["expected_act"],
            "required_slots": variant.get("required_slots", []),
            "expected_answer_slots": variant.get("expected_answer_slots", {}),
            "invalid_values": variant.get("invalid_values", []),
            "gold_state_at_trigger": variant.get("gold_state_at_trigger", {}),
            "trigger_turn_id": trigger_id,
        }
        results[variant["variant_id"]] = value
    return results



def _replace_rows(
    base_rows: List[Dict[str, Any]], replacements: List[Dict[str, Any]], key: str
) -> List[Dict[str, Any]]:
    values = {row[key]: deepcopy(row) for row in base_rows}
    for row in replacements:
        values[row[key]] = deepcopy(row)
    return list(values.values())


def derive_variant_annotation_bundle(
    base_graph: Dict[str, Any],
    base_annotations: Dict[str, Any],
    variant_spec: Dict[str, Any],
    variant_episode: Dict[str, Any],
) -> Dict[str, Any]:
    """Derive complete variant scoring gold from A annotations plus declarative overrides."""
    derivation = variant_spec.get("annotation_derivation", {})
    turns = {
        turn["turn_id"]: turn
        for session in variant_episode["sessions"]
        for turn in session["turns"]
    }
    user_turn_ids = {turn_id for turn_id, turn in turns.items() if turn["speaker"] == "user"}
    remove_ids = set(derivation.get("remove_memory_ids", []))
    units = {
        unit["memory_id"]: deepcopy(unit)
        for unit in base_graph["memory_units"]
        if unit["memory_id"] not in remove_ids
    }
    for memory_id, override in derivation.get("memory_unit_overrides", {}).items():
        if memory_id not in units:
            raise ValueError(f'{variant_spec["variant_id"]}: override missing memory {memory_id}')
        units[memory_id].update(deepcopy(override))
    for unit in derivation.get("memory_unit_additions", []):
        if unit["memory_id"] in units:
            raise ValueError(f'{variant_spec["variant_id"]}: duplicate added memory')
        units[unit["memory_id"]] = deepcopy(unit)

    candidates = [
        deepcopy(row)
        for row in base_annotations["candidate_memory_turns"]
        if row["turn_id"] in user_turn_ids
    ]
    candidates = _replace_rows(
        candidates, derivation.get("candidate_turn_replacements", []), "turn_id"
    )

    def delta_is_visible(row: Dict[str, Any]) -> bool:
        sources = [source for delta in row["gold_delta"] for source in delta.get("source", [])]
        return all(source in turns for source in sources)

    deltas = [deepcopy(row) for row in base_annotations["memory_deltas"] if delta_is_visible(row)]
    deltas = _replace_rows(
        deltas, derivation.get("delta_checkpoint_replacements", []), "checkpoint"
    )
    states = [
        deepcopy(row)
        for row in base_annotations["gold_states"]
        if row["after_turn_id"] in turns
    ]
    states = _replace_rows(
        states, derivation.get("gold_state_replacements", []), "checkpoint"
    )
    clarifications = [
        deepcopy(row)
        for row in base_annotations["clarification_checkpoints"]
        if row["user_turn_id"] in user_turn_ids
    ]
    replacements = list(derivation.get("clarification_checkpoint_replacements", []))
    single = derivation.get("clarification_checkpoint_replacement")
    if single:
        replacements.append(single)
    if replacements:
        clarifications = _replace_rows(clarifications, replacements, "checkpoint_id")
    return {
        "family_id": base_annotations["family_id"],
        "episode_id": variant_spec["episode_id"],
        "variant_id": variant_spec["variant_id"],
        "condition": variant_spec["condition"],
        "expected_act": variant_spec["expected_act"],
        "trigger_turn_id": base_annotations["counterfactual_family"]["trigger_turn_id"],
        "memory_units": list(units.values()),
        "candidate_memory_turns": candidates,
        "memory_deltas": deltas,
        "gold_states": states,
        "clarification_checkpoints": clarifications,
        "derivation_record": {
            "base_variant": base_annotations["counterfactual_family"]["base_variant_id"],
            "removed_memory_ids": sorted(remove_ids),
            "added_memory_ids": [unit["memory_id"] for unit in derivation.get("memory_unit_additions", [])],
            "overridden_candidate_turns": [row["turn_id"] for row in derivation.get("candidate_turn_replacements", [])],
            "overridden_delta_checkpoints": [row["checkpoint"] for row in derivation.get("delta_checkpoint_replacements", [])],
            "overridden_gold_states": [row["checkpoint"] for row in derivation.get("gold_state_replacements", [])],
        },
    }

