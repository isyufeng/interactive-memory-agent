"""Per-turn retrieval gold and per-checkpoint state scoring."""

import json
from pathlib import Path

from memory_dataset.eval.probe import run_probe
from memory_dataset.retrieval import derive_retrieval_gold

PACKAGE = Path("review_packages/family_0001")
RELEASE = Path("release_packages/family_0001")


def _artifacts():
    graph = json.loads((PACKAGE / "03_memory_graph/memory_graph.json").read_text())
    branches = json.loads((PACKAGE / "08_clarification/branches.json").read_text())
    dialogue = json.loads((PACKAGE / "05_dialogue/dialogue.json").read_text())
    return graph, branches, dialogue


def test_retrieval_gold_is_derived_not_authored():
    graph, branches, dialogue = _artifacts()
    published = json.loads((PACKAGE / "08_clarification/retrieval_gold.json").read_text())
    assert derive_retrieval_gold(graph, branches, dialogue) == published


def test_only_live_units_are_required_and_retired_ones_become_distractors():
    graph, branches, dialogue = _artifacts()
    gold = derive_retrieval_gold(graph, branches, dialogue)
    rows = {row["turn_id"]: row for row in gold["checkpoints"]}
    # At the trigger, the unresolved recommenders unit is required and the earlier
    # tentative one is a stale distractor.
    trigger = rows["S5T1"]
    assert [item["memory_id"] for item in trigger["required"]] == ["m_0001_10"]
    # Both earlier recommenders units are superseded by the trigger, so both are stale:
    # m_0001_13 is the S2T9 shortlist and m_0001_09 the S3T11 role list.
    assert [item["memory_id"] for item in trigger["stale_distractors"]] == [
        "m_0001_09", "m_0001_13"
    ]
    assert trigger["evidence_turns"] == ["S4T7"]


def test_checkpoints_without_required_slots_are_not_scored():
    graph, branches, dialogue = _artifacts()
    gold = derive_retrieval_gold(graph, branches, dialogue)
    scored = {row["turn_id"] for row in gold["checkpoints"]}
    # S4T9 declares no required slots, so there is nothing to retrieve there.
    assert "S4T9" not in scored


def test_retrieval_gold_ships_hidden_never_public():
    assert (RELEASE / "hidden/base/retrieval_gold.json").exists()
    for path in (RELEASE / "public").iterdir():
        assert "retrieval_gold" not in path.read_text(encoding="utf-8")


def test_state_is_scored_at_every_checkpoint_not_only_the_last():
    report = run_probe(RELEASE, Path("specs/runtime_limits.yaml"))
    per_checkpoint = report["full_episode"]["oracle"]["per_checkpoint"]
    gold_states = (PACKAGE / "07_memory_states/gold_states.jsonl").read_text().splitlines()
    assert len(per_checkpoint) == len([line for line in gold_states if line.strip()])
    # Scoring only the final snapshot would never see a tentative memory at all.
    assert sum(row["gold_tentative"] for row in per_checkpoint.values()) > 0


def test_status_is_actually_measured():
    report = run_probe(RELEASE, Path("specs/runtime_limits.yaml"))
    full = report["full_episode"]
    # The oracle declares tentative correctly; the hoarders write everything as active.
    assert full["oracle"]["tentative_as_confirmed_rate"] == 0.0
    # Not exactly 1.0: store_all exhausts the 20-record budget on this family, so the
    # last gold-tentative memory is never stored and cannot be counted as demoted.
    # The metric still has to separate the two baselines by most of its range.
    assert full["store_all"]["tentative_as_confirmed_rate"] >= 0.8
    assert full["store_all"]["budget_violations"] > 0


def test_retrieval_metrics_are_now_computable():
    report = run_probe(RELEASE, Path("specs/runtime_limits.yaml"))
    oracle = report["full_episode"]["oracle"]
    assert oracle["evidence_recall_at_k"] == 1.0
    assert oracle["hit_at_k"] == 1.0
    assert oracle["stale_evidence_ratio"] == 0.0
    assert report["full_episode"]["no_memory"]["evidence_recall_at_k"] == 0.0
