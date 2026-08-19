"""Agent-invented slot names must not be scored as memory failures."""

import json
from pathlib import Path

import pytest

from memory_dataset.eval.memory_api import MemoryAPI, MemoryStore
from memory_dataset.eval.slot_alias import build_slot_resolver, resolve_bucket

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = [f"family_{i:04d}" for i in range(1, 6)]


def _gold_slots(family):
    graph = json.loads((ROOT / f"episode_specs/{family}/memory_graph.json").read_text("utf-8"))
    return sorted({unit["slot"] for unit in graph["memory_units"]})


@pytest.mark.parametrize("family", FAMILIES)
def test_attribute_names_are_unique_within_a_family(family):
    """The bare-attribute fallback is only safe while this holds."""
    slots = _gold_slots(family)
    attributes = [slot.split(".")[-1] for slot in slots]
    assert len(attributes) == len(set(attributes)), f"{family} has an ambiguous attribute"


@pytest.mark.parametrize("family", FAMILIES)
def test_dropping_the_entity_prefix_resolves(family):
    resolve = build_slot_resolver(_gold_slots(family))
    for slot in _gold_slots(family):
        assert resolve(slot.split(".")[-1]) == slot


def test_case_and_separator_differences_resolve():
    resolve = build_slot_resolver(["dog.daycare_location"])
    for written in ("dog.daycare_location", "Dog.Daycare_Location", "dog-daycare-location",
                    "daycare_location", "DaycareLocation", "pet.daycare_location"):
        assert resolve(written) == "dog.daycare_location", written


def test_a_genuinely_different_slot_is_not_guessed():
    """Crediting "daycare" for "daycare_location" would reward a slot never identified."""
    resolve = build_slot_resolver(["dog.daycare_location"])
    assert resolve("dog.daycare") == "dog.daycare"
    assert resolve("dog.vet") == "dog.vet"


def test_ambiguous_attribute_is_left_alone():
    resolve = build_slot_resolver(["family.car_seat", "outing.car_seat"])
    assert resolve("car_seat") == "car_seat"
    assert resolve("family.car_seat") == "family.car_seat"


def test_resolve_bucket_merges_collisions():
    resolve = build_slot_resolver(["dog.name"])
    merged = resolve_bucket({"name": "Lumi", "dog.name": "Lumi"}, resolve)
    assert set(merged) == {"dog.name"}
    assert merged["dog.name"] == ["Lumi", "Lumi"]


def test_known_slots_exposes_only_what_the_episode_has_reached():
    store = MemoryStore(max_records=20, max_retrieved_per_turn=8)
    api = MemoryAPI(store)
    assert api.known_slots() == []
    store.apply({"op": "ADD", "target": "dog.name", "value": "Lumi"}, "S1T1")
    assert api.known_slots() == ["dog.name"]
