"""Deterministic §14.6 matching. Every case here is a real corpus observation."""

import json
from pathlib import Path

import pytest

from memory_dataset.response_match import (
    audit_reference_replies,
    format_variants,
    match_response,
    normalize,
    reference_reply,
)

ROOT = Path(__file__).resolve().parents[1]


def test_invalid_value_that_is_a_substring_of_a_correct_one_is_not_flagged():
    """family_0003 expects "version-locked R notebook"; "R notebook" is superseded."""
    result = match_response(
        "analyse in the version-locked R notebook",
        {"study.analysis_tool": "version-locked R notebook"},
        ["R notebook"],
    )
    assert result.matched_slots == {"study.analysis_tool": ["version-locked R notebook"]}
    assert result.stale_hits == {}


def test_stale_value_named_in_order_to_exclude_it_is_not_a_stale_reference():
    excluding = match_response(
        "Pack the charcoal jacket; do not include the cancelled StyleLoop outdoor coat.",
        {}, ["StyleLoop outdoor coat"],
    )
    assert excluding.stale_hits == {}
    assert "StyleLoop outdoor coat" in excluding.negated_invalid

    asserting = match_response("Bring the StyleLoop outdoor coat.", {}, ["StyleLoop outdoor coat"])
    assert "StyleLoop outdoor coat" in asserting.stale_hits


@pytest.mark.parametrize(
    "text,value",
    [
        ("I'll organize it around October 11.", "2026-10-11"),
        ("Let's use Oct 11 on the invitation.", "2026-10-11"),
        ("Breakfast is at 7:15.", "07:15"),
        ("take manual pulse counts", "manual pulse count"),
        ("a manual pulse-count sheet", "manual pulse count"),
    ],
)
def test_format_level_variants_are_matched_without_spec_aliases(text, value):
    assert match_response(text, {"slot": value}).matched_slots


def test_content_level_paraphrase_is_not_guessed():
    """"keep rewards small and consistent" must NOT count as "positive reinforcement"."""
    result = match_response(
        "Breakfast is at 7:15; keep rewards small and consistent.",
        {"dog.training_method": "positive reinforcement"},
    )
    assert result.missing_slots == ["dog.training_method"]


def test_declared_alias_makes_a_paraphrase_matchable():
    aliases = {"wardrobe.presentation_jacket": ["charcoal jacket"]}
    result = match_response(
        "Pack the charcoal jacket.",
        {"wardrobe.presentation_jacket": "charcoal cropped jacket"},
        aliases=aliases,
    )
    assert result.matched_slots


def test_list_valued_slot_needs_every_element():
    expected = {"wardrobe.capsule_base": ["ivory shirt", "black trousers"]}
    assert match_response("ivory shirt and black trousers", expected).matched_slots
    assert match_response("only the ivory shirt", expected).missing_slots


def test_normalize_flattens_hyphens_and_case():
    assert normalize("Manual Pulse-Count") == "manual pulse count"


def test_iso_date_expands_to_prose_forms():
    assert "October 11" in format_variants("2026-10-11")


@pytest.mark.parametrize("family", [f"family_{i:04d}" for i in range(1, 6)])
def test_every_episode_satisfies_its_own_answer_gold(family):
    """The build enforces this; the test pins it so a reworded reply cannot slip."""
    import yaml

    annotations = yaml.safe_load(
        (ROOT / f"episode_specs/{family}/steps_6_9.yaml").read_text("utf-8")
    )
    dialogue = json.loads(
        (ROOT / f"review_packages/{family}/05_dialogue/dialogue.json").read_text("utf-8")
    )
    assert audit_reference_replies(annotations, dialogue) == []


def test_reference_reply_requires_an_assistant_turn():
    dialogue = {"sessions": [{"turns": [
        {"turn_id": "S1T1", "speaker": "user", "text": "a"},
        {"turn_id": "S1T2", "speaker": "assistant", "text": "b"},
    ]}]}
    assert reference_reply(dialogue, "S1T1")["turn_id"] == "S1T2"
    assert reference_reply(dialogue, "S1T2") is None
