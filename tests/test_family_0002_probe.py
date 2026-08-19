from pathlib import Path

from memory_dataset.eval.probe import run_probe


def test_family_0002_oracle_handles_confirm_and_retract_without_false_penalties():
    report = run_probe(Path("release_packages/family_0002"))
    oracle = report["full_episode"]["oracle"]

    assert oracle["critical_memory_recall"] == 1.0
    assert oracle["state_f1"] == 1.0
    assert oracle["stale_memory_rate"] == 0.0
    assert oracle["superseded_retention"] == 1.0
    assert oracle["tentative_as_confirmed_rate"] == 0.0
    assert oracle["destructive_updates"] == 0
    assert oracle["stale_evidence_ratio"] == 0.0
    assert report["counterfactual"]["oracle"]["act_accuracy"] == 1.0


def test_two_checkpoints_on_one_turn_are_both_scored():
    """family_0003's S3T7 carries CP_S3T7_NO_CLARIFY and CP_S3T7_EXPIRED_SENSOR.

    Keying by user_turn_id dropped the first one silently; both are assertions about
    that turn and both must count.
    """
    import json
    from memory_dataset.eval.probe import merge_checkpoints_by_turn, score_clarification

    cps = json.loads(
        Path("release_packages/family_0003/hidden/base/branches.json").read_text("utf-8")
    )["checkpoints"]
    doubled = [c for c in cps if c["user_turn_id"] == "S3T7"]
    assert len(doubled) == 2, "fixture changed; pick another doubled turn"

    always_clarify = {
        "transcript": [
            {"turn_id": c["user_turn_id"],
             "output": {"dialogue_act": {"type": "ASK_CLARIFICATION", "target_slots": []}}}
            for c in cps
        ]
    }
    scored = score_clarification(always_clarify, cps)
    negatives = sum(1 for c in cps if not c["clarification_required"])
    assert negatives == 4, "family_0003 has four non-clarifying checkpoints"
    # rate is 1.0 either way; what matters is that the denominator counted all four
    assert scored["unnecessary_clarification_rate"] == 1.0

    merged = merge_checkpoints_by_turn(cps)
    assert len(merged) == 4, "one entry per turn for the agent-facing map"
    assert merged["S3T7"]["gold_dialogue_act"] == "RESPOND"
    assert merged["S3T7"]["accepted_targets"] == ["study.heart_rate_method"]


def test_conflicting_acts_on_one_turn_are_rejected():
    """The merge is only safe because the validator forbids disagreement."""
    import yaml
    from memory_dataset.validators.lifecycle import validate_lifecycle_annotations
    import json as _json

    fam = Path("episode_specs/family_0003")
    ann = yaml.safe_load((fam / "steps_6_9.yaml").read_text("utf-8"))
    graph = _json.loads((fam / "memory_graph.json").read_text("utf-8"))
    dialogue = _json.loads(
        Path("review_packages/family_0003/05_dialogue/dialogue.json").read_text("utf-8")
    )
    for cp in ann["clarification_checkpoints"]:
        if cp["checkpoint_id"] == "CP_S3T7_NO_CLARIFY":
            cp["gold_dialogue_act"] = "ASK_CLARIFICATION"
    report = validate_lifecycle_annotations(ann, dialogue, graph)
    assert any("disagree on gold_dialogue_act" in e for e in report["errors"])
