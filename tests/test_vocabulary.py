"""The conventions shared by every package layer."""

from pathlib import Path

import pytest

from memory_dataset import artifacts, vocabulary
from memory_dataset.eval import memory_api
from memory_dataset.validators import graph, replay


def test_the_three_turn_matchers_are_not_interchangeable():
    """Collapsing them would break a caller; each strength has exactly one job."""
    branch = "S5T3_BRANCH_CORRECT"

    # Strict: a branch turn is not a real turn, and graph.py depends on the rejection.
    assert vocabulary.TURN_PATTERN.match("S5T3")
    assert not vocabulary.TURN_PATTERN.match(branch)
    assert vocabulary.BRANCH_TURN_PATTERN.match(branch).group(1) == "S5T3"

    # Lenient: a branch turn happens where its anchor happens.
    assert vocabulary.parse_turn_position(branch) == (5, 3)
    assert vocabulary.parse_turn_position("S5T3") == (5, 3)

    # Anywhere: checkpoint labels embed a turn reference without being one, and the
    # lenient matcher is anchored, so it must not accept a label.
    assert vocabulary.find_turn_position("after_S1T3") == (1, 3)
    with pytest.raises(ValueError):
        vocabulary.parse_turn_position("after_S1T3")


def test_unparseable_ids_raise_rather_than_sorting_to_the_front():
    """A silent (0, 0) would corrupt a replay's ordering instead of failing it."""
    with pytest.raises(ValueError):
        vocabulary.parse_turn_position("nonsense")
    assert vocabulary.find_turn_position("nonsense") is None


def test_turn_anchor_is_identity_for_real_turns():
    assert vocabulary.turn_anchor("S5T3_BRANCH_CORRECT") == "S5T3"
    assert vocabulary.turn_anchor("S5T3") == "S5T3"


def test_gold_and_agent_operations_stay_deliberately_unequal():
    """protocol §3: UPDATE is agent-only because an in-place value change is invisible
    to replay; CONFIRM is gold-only because an agent cannot declare a value confirmed."""
    assert "UPDATE" not in vocabulary.GOLD_OPERATIONS
    assert "CONFIRM" in vocabulary.GOLD_OPERATIONS
    assert "UPDATE" in vocabulary.AGENT_OPERATIONS
    assert "CONFIRM" not in vocabulary.AGENT_OPERATIONS


def test_there_is_no_second_operation_vocabulary():
    """`artifacts.py` carried a dead `OPERATIONS` tuple that listed UPDATE on the gold
    side, contradicting GOLD_OPERATIONS. Nothing imported it, so nothing broke — but a
    future import would have quietly admitted an unscorable operation."""
    assert not hasattr(artifacts, "OPERATIONS")
    assert artifacts.GOLD_OPERATIONS is vocabulary.GOLD_OPERATIONS


def test_every_layer_reads_the_same_bucket_names():
    """Build, annotation and evaluation must agree on what a state snapshot contains."""
    assert replay.LIVE_BUCKETS is vocabulary.LIVE_BUCKETS
    assert memory_api.LIVE_STATUSES is vocabulary.LIVE_BUCKETS
    assert graph.TURN_PATTERN is vocabulary.TURN_PATTERN
    assert set(vocabulary.STATUS_BUCKETS.values()) <= set(vocabulary.LIVE_BUCKETS)
    assert set(vocabulary.ALL_BUCKETS) == set(vocabulary.LIVE_BUCKETS) | set(
        vocabulary.RETIRED_BUCKETS
    )


def test_vocabulary_holds_no_episode_content():
    """No family, session, memory or turn id may live in `src/`."""
    source = Path(vocabulary.__file__).read_text(encoding="utf-8")
    assert "family_0001" not in source
    assert "m_0001" not in source
