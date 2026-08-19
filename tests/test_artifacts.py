import json
from pathlib import Path

import pytest
import yaml

from memory_dataset.artifacts import ARTIFACT_MODELS, validate_artifact

SPEC = Path("episode_specs/family_0001")
DOCUMENTS = {
    "episode_spec": (SPEC / "episode.yaml", yaml.safe_load),
    "scenario_card": (SPEC / "scenario_card.yaml", yaml.safe_load),
    "memory_graph": (SPEC / "memory_graph.json", json.loads),
    "session_plan": (SPEC / "session_plan.yaml", yaml.safe_load),
    "dialogue": (SPEC / "dialogue_draft.json", json.loads),
    "lifecycle_annotations": (SPEC / "steps_6_9.yaml", yaml.safe_load),
}


def load(kind):
    path, loader = DOCUMENTS[kind]
    return loader(path.read_text(encoding="utf-8"))


def test_every_artifact_kind_has_a_model():
    assert set(DOCUMENTS) == set(ARTIFACT_MODELS)


@pytest.mark.parametrize("kind", sorted(DOCUMENTS))
def test_authored_specs_match_their_schema(kind):
    validate_artifact(kind, load(kind))


def test_unknown_key_is_rejected():
    graph = load("memory_graph")
    graph["memory_units"][0]["statuss"] = graph["memory_units"][0].pop("status")
    with pytest.raises(ValueError, match="memory_graph does not match its schema"):
        validate_artifact("memory_graph", graph)


def test_split_yaml_flow_mapping_is_rejected():
    """A comma in an unquoted flow mapping used to truncate branch replies silently."""
    annotations = load("lifecycle_annotations")
    reply = annotations["clarification_checkpoints"][1]["branches"]["wrong_target"]
    reply["next_user_turn"] = {"text": "truncated", "and the stray tail.": None}
    with pytest.raises(ValueError, match="extra_forbidden|does not match its schema"):
        validate_artifact("lifecycle_annotations", annotations)


def test_branch_replies_are_intact_sentences():
    annotations = load("lifecycle_annotations")
    for checkpoint in annotations["clarification_checkpoints"]:
        for branch in (checkpoint.get("branches") or {}).values():
            text = branch["next_user_turn"]["text"]
            assert text.endswith((".", "?", "!")), f"{text!r} looks truncated"
