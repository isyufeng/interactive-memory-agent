"""Conventions shared by all three layers: turn-id grammar, state buckets, vocabularies.

These are the strings the build, annotation and evaluation layers must agree on. Before
this module the turn-id grammar was written six times in three shapes and the bucket
tuple `("active", "tentative", "unresolved")` appeared as six separate literals; none was
wrong, but changing a convention meant grepping for all of them.

Nothing here knows about any episode. Family-specific content belongs in
`episode_specs/`, never in `src/`.

Turn matching comes in three strengths on purpose — collapsing them would break a caller:

* `TURN_PATTERN` rejects branch turns, because `validators/graph` routes those through
  `BRANCH_TURN_PATTERN` separately and must not silently accept one for the other;
* `parse_turn_position` accepts them and reports the anchor's position, which is what
  ordering and position auditing want — a branch turn happens where its anchor happens;
* `find_turn_position` searches anywhere in the string, for checkpoint *labels* such as
  `"after_S1T3"` that embed a turn reference rather than being one.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

# --- identifiers -------------------------------------------------------------------

TURN_ID = r"^S\d+T\d+(?:_BRANCH_[A-Z][A-Z_]*)?$"
FAMILY_ID = r"^family_\d{4}$"

BRANCH_SEPARATOR = "_BRANCH_"

# Exactly a real turn. A branch turn must not match.
TURN_PATTERN = re.compile(r"^S(\d+)T(\d+)$")
# A hypothetical continuation anchored to a real turn, e.g. S5T3_BRANCH_CORRECT.
# The label is a word, not a single letter, so it cannot collide with a variant id.
BRANCH_TURN_PATTERN = re.compile(r"^(S\d+T\d+)_BRANCH_[A-Z][A-Z_]*$")

_TURN_PREFIX = re.compile(r"^S(\d+)T(\d+)")
_TURN_ANYWHERE = re.compile(r"S(\d+)T(\d+)")


def turn_anchor(turn_id: str) -> str:
    """The real turn a branch turn hangs off; a real turn is its own anchor."""
    return str(turn_id).split(BRANCH_SEPARATOR)[0]


def parse_turn_position(turn_id: str) -> Tuple[int, int]:
    """`(session, index)` for ordering. A branch turn reports its anchor's position.

    Raises on anything that is not a turn reference: a caller sorting by position cannot
    do anything sensible with an unparseable id, and silently sorting it to the front
    would corrupt a replay.
    """
    match = _TURN_PREFIX.match(str(turn_id or ""))
    if match is None:
        raise ValueError(f"cannot extract session/turn position from {turn_id!r}")
    return int(match.group(1)), int(match.group(2))


def find_turn_position(label: str) -> Optional[Tuple[int, int]]:
    """`(session, index)` embedded anywhere in `label`, or None.

    For checkpoint labels such as "after_S1T3" that reference a turn without being one.
    Returns None rather than raising, because the caller reports it as a validation
    error with its own context.
    """
    match = _TURN_ANYWHERE.search(str(label or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


# --- state buckets -----------------------------------------------------------------

# The buckets a gold snapshot and an agent's store both report. Live buckets hold one
# active value per slot; the retired ones are sets of memory ids, and they are scored
# (`superseded_retention`), so they are part of the state, not a bin.
LIVE_BUCKETS = ("active", "tentative", "unresolved")
RETIRED_BUCKETS = ("superseded", "retracted")
ALL_BUCKETS = (*LIVE_BUCKETS, *RETIRED_BUCKETS)

# A unit's `status` names its lifecycle state; the bucket it lands in is derived.
# "confirmed" is a unit status, "active" is where it shows up in a snapshot.
STATUS_BUCKETS = {"confirmed": "active", "tentative": "tentative", "unresolved": "unresolved"}


# --- annotation vocabularies ---------------------------------------------------------

STORAGE_LABELS = ("must_store", "optional_store", "must_not_store")

# Frozen by specs/benchmark_protocol.md §3 (protocol 0.1.0, approved 2026-08-07).
# Two vocabularies with different jobs; they are deliberately NOT equal.
#
# Gold side: what an annotation may claim happened. No UPDATE — an in-place value change
# is invisible to replay, which tracks memory_ids per bucket, never values, so anything
# whose value changes must mint a new memory_id.
#
# Agent side (specs/agent_output.schema.json): what a system under test may emit.
# No CONFIRM — re-confirming an already-active value produces no state change, so the
# agent should emit NOOP. UPDATE is allowed there and is precisely what the Destructive
# Update Rate metric measures.
#
# `artifacts.py` used to carry a third, unreferenced `OPERATIONS` tuple that included
# UPDATE on the gold side, contradicting `GOLD_OPERATIONS` a few hundred lines below it.
# It was dead, so nothing was wrong at runtime, but importing it would have quietly
# admitted an unscorable operation. Removed when this module landed.
GOLD_OPERATIONS = (
    "ADD", "CONFIRM", "SUPERSEDE", "MARK_UNRESOLVED",
    "RESOLVE", "RETRACT", "EXPIRE", "NOOP",
)
AGENT_OPERATIONS = (
    "ADD", "UPDATE", "SUPERSEDE", "MARK_UNRESOLVED", "RESOLVE", "RETRACT", "NOOP",
)

DIALOGUE_ACTS = ("RESPOND", "ASK_CLARIFICATION")

# A unit's declared lifecycle state. Wider than STATUS_BUCKETS, which only maps the
# states a snapshot reports; "expired" and "transient" never reach a live bucket.
LIFECYCLE_STATES = (
    "tentative", "confirmed", "unresolved", "superseded",
    "retracted", "expired", "transient",
)
