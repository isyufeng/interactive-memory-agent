"""Step 12: the published payload must expose exactly the §2.1 whitelist, and no more."""

import json
from copy import deepcopy
from pathlib import Path

from memory_dataset.release import item_id_for, package_release, prepare_release
from memory_dataset.validators.release import validate_public_episode, validate_release_bundle

PACKAGE = Path("review_packages/family_0001")


def _bundle():
    return prepare_release(PACKAGE)


def test_published_episode_carries_only_whitelisted_fields():
    bundle = _bundle()
    for name, episode in bundle["public"].items():
        assert set(episode) == {"item_id", "language", "user_id", "sessions", "images"}, name
        for session in episode["sessions"]:
            assert set(session) == {"session_id", "date", "turns"}
            for turn in session["turns"]:
                assert set(turn) == {"turn_id", "speaker", "text", "image_ids"}


def test_construction_metadata_never_reaches_the_published_payload():
    blob = json.dumps(_bundle()["public"], ensure_ascii=False)
    for banned in (
        "expected_act",
        "session_purpose",
        "counterfactual",
        "persona",
        "provenance",
        "episode_id",
        "family_id",
        "source_turn_refs",
        "derivation",
    ):
        assert banned not in blob, f"{banned} leaked into the published payload"


def test_a_leaked_field_fails_validation():
    bundle = _bundle()
    leaked = deepcopy(bundle["public"]["A.json"])
    leaked["session_purpose"] = "resolve recommender identities"
    errors = validate_public_episode(leaked, "public/A.json")
    assert any("leaks non-public fields" in error for error in errors)


def test_a_leaked_turn_field_fails_validation():
    bundle = _bundle()
    leaked = deepcopy(bundle["public"]["A.json"])
    leaked["sessions"][0]["turns"][0]["derivation"] = "newly_generated"
    errors = validate_public_episode(leaked, "public/A.json")
    assert any("leaks non-public fields" in error for error in errors)


def test_full_episode_and_base_variant_do_not_share_an_item_id():
    # Both derive from episode_id family_0001_A; only the role namespace separates them.
    assert item_id_for("family_0001_A", "full_episode") != item_id_for(
        "family_0001_A", "variant_prefix"
    )
    bundle = _bundle()
    ids = [row["item_id"] for row in bundle["manifest"]["items"]]
    ids.append(bundle["manifest"]["full_episode"]["item_id"])
    assert len(set(ids)) == len(ids)


def test_item_id_collision_is_rejected():
    bundle = _bundle()
    bundle["manifest"]["full_episode"]["item_id"] = bundle["manifest"]["items"][0]["item_id"]
    report = validate_release_bundle(bundle)
    assert not report["passed"]
    assert any("collision" in error for error in report["errors"])


def test_item_id_hides_family_and_variant_identity():
    bundle = _bundle()
    for row in bundle["manifest"]["items"]:
        assert "family_0001" not in row["item_id"]
        assert row["variant_id"] not in row["item_id"].upper()


def test_gold_stays_in_the_hidden_half():
    bundle = _bundle()
    assert set(bundle["hidden"]) == {"base", "A", "B", "C"}
    for variant_id in ("A", "B", "C"):
        assert bundle["hidden"][variant_id]["gold_states.jsonl"]
        assert bundle["hidden"][variant_id]["branches.json"]


def test_trigger_turn_is_the_last_published_turn_of_every_variant():
    bundle = _bundle()
    trigger = bundle["manifest"]["trigger_turn_id"]
    texts = set()
    for row in bundle["manifest"]["items"]:
        episode = bundle["public"][row["public_file"]]
        last = episode["sessions"][-1]["turns"][-1]
        assert last["turn_id"] == trigger
        texts.add(last["text"])
    assert len(texts) == 1, "the trigger text must stay byte-identical across variants"


def test_packaging_is_deterministic(tmp_path):
    first = package_release(Path("review_packages"), tmp_path / "a")
    second = package_release(Path("review_packages"), tmp_path / "b")
    assert sorted(p.name for p in first["family_0001"]) == sorted(
        p.name for p in second["family_0001"]
    )
    for path in first["family_0001"]:
        mirror = tmp_path / "b" / path.relative_to(tmp_path / "a")
        assert path.read_bytes() == mirror.read_bytes()
