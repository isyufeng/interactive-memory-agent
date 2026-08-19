"""Reconcile the slot names an agent invents with the slot names the gold uses.

Scoring compares slots by string. The deterministic baselines all derive from gold, so
they use gold names and this never mattered. A real agent has to invent a name the first
time it stores something, and it cannot guess `wardrobe.capsule_base`. Measured on
family_0004: an agent that stores exactly the right values at exactly the right turns
scores `critical_memory_recall` 0.0 instead of 1.0 purely because it wrote
`daycare_location` rather than `dog.daycare_location`.

This resolves only *notation*, never meaning. `daycare` will not match
`daycare_location`; guessing there would credit an agent for a slot it did not identify.
Every gold slot's attribute is unique within its family, so dropping the entity prefix is
unambiguous — that is checked at build time by `validators/graph.py` and asserted in
`tests/test_slot_alias.py`.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, Optional

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _key(slot: str) -> str:
    return _NON_ALNUM.sub("", str(slot).casefold())


def build_slot_resolver(gold_slots: Iterable[str]) -> Callable[[Optional[str]], Optional[str]]:
    """Map an agent-written slot name onto the canonical gold slot, or leave it alone.

    Three forms resolve, in order of decreasing confidence:
      1. exact match after case and separator normalisation
      2. the bare attribute, when it is unique in this family (`daycare_location`)
      3. a different entity prefix on a unique attribute (`pet.daycare_location`)

    An unresolved name is returned unchanged, so it still counts as a write to some slot
    and still costs budget — it simply will not be credited against gold.
    """
    canonical: Dict[str, str] = {}
    by_attribute: Dict[str, Optional[str]] = {}
    for slot in gold_slots:
        canonical[_key(slot)] = slot
        attribute = _key(str(slot).split(".")[-1])
        # None marks an ambiguous attribute: two gold slots share it, so the bare form
        # cannot be resolved and must not be guessed.
        by_attribute[attribute] = None if attribute in by_attribute else slot

    def resolve(slot: Optional[str]) -> Optional[str]:
        if slot is None:
            return None
        key = _key(slot)
        if key in canonical:
            return canonical[key]
        attribute = _key(str(slot).split(".")[-1])
        return by_attribute.get(attribute) or slot

    return resolve


def resolve_bucket(bucket: Dict[str, object], resolve: Callable) -> Dict[str, object]:
    """Rewrite a snapshot bucket's keys through the resolver, merging any collisions."""
    out: Dict[str, object] = {}
    for slot, value in (bucket or {}).items():
        target = resolve(slot)
        values = value if isinstance(value, list) else [value]
        existing = out.get(target)
        if existing is None:
            out[target] = list(values)
        else:
            existing.extend(values)
    return out
