"""Step 10: replay the gold deltas and prove they reconstruct the gold states.

`memory_deltas` is operation-level gold and `gold_states` is state-level gold. They
are authored separately, so nothing but a replay can show they agree: reference
checks only prove that every cited ID exists, not that applying the operations in
order produces the recorded state.
"""

from typing import Any, Dict, List, Optional

# Delta checkpoints are labels such as "after_S1T3", not bare turn IDs, so ordering uses
# the turn reference embedded in the label, not the label itself.
from ..vocabulary import LIVE_BUCKETS, STATUS_BUCKETS, find_turn_position


def _as_ids(value: Any) -> List[str]:
    return list(value) if isinstance(value, list) else [value]


def _normalize(bucket: Dict[str, Any]) -> Dict[str, List[str]]:
    return {slot: sorted(_as_ids(value)) for slot, value in (bucket or {}).items()}


class _State:
    """The state a correct agent would hold after some prefix of the dialogue."""

    def __init__(self) -> None:
        self.buckets: Dict[str, Dict[str, Any]] = {
            bucket: {} for bucket in LIVE_BUCKETS
        }
        self.superseded: set = set()
        self.retracted: set = set()

    def _discard(self, memory_id: str) -> None:
        for bucket in self.buckets.values():
            for slot, value in list(bucket.items()):
                remaining = [item for item in _as_ids(value) if item != memory_id]
                if len(remaining) == len(_as_ids(value)):
                    continue
                if remaining:
                    bucket[slot] = remaining if len(remaining) > 1 else remaining[0]
                else:
                    del bucket[slot]

    def apply(self, delta: Dict[str, Any], units: Dict[str, Dict[str, Any]]) -> List[str]:
        errors: List[str] = []
        retired = [item for item in [delta.get("old_memory_id")] if item]
        retired += delta.get("old_memory_ids", [])
        # `retirement` is declared on the delta, so this stays op-agnostic: it never
        # asks whether the operation was RETRACT, only where the ids were sent.
        destination = (
            self.retracted if delta.get("retirement") == "retracted" else self.superseded
        )
        for memory_id in retired:
            self._discard(memory_id)
            destination.add(memory_id)
        new_id = delta.get("new_memory_id")
        if not new_id:
            return errors
        unit = units.get(new_id)
        if unit is None:
            return [f"replay: delta introduces unknown memory {new_id}"]
        bucket_name = STATUS_BUCKETS.get(unit["status"])
        if bucket_name is None:
            return [f"replay: memory {new_id} has status {unit['status']}, which has no bucket"]
        bucket = self.buckets[bucket_name]
        current = bucket.get(unit["slot"])
        if current is None:
            bucket[unit["slot"]] = new_id
        else:
            bucket[unit["slot"]] = sorted(set(_as_ids(current) + [new_id]))
        return errors

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active": _normalize(self.buckets["active"]),
            "tentative": _normalize(self.buckets["tentative"]),
            "unresolved": _normalize(self.buckets["unresolved"]),
            "superseded": sorted(self.superseded),
            "retracted": sorted(self.retracted),
        }


def replay_errors(
    memory_units: List[Dict[str, Any]],
    memory_deltas: List[Dict[str, Any]],
    gold_states: List[Dict[str, Any]],
    label: str = "",
) -> List[str]:
    """Apply every delta in turn order and compare against each gold snapshot."""
    units = {unit["memory_id"]: unit for unit in memory_units}
    prefix = f"{label}: " if label else ""
    errors: List[str] = []

    def position(value: Optional[str]) -> tuple:
        found = find_turn_position(value)
        if found is None:
            errors.append(f"{prefix}replay cannot order checkpoint {value!r}")
            return (0, 0)
        return found

    ordered_deltas = sorted(memory_deltas, key=lambda row: position(row["checkpoint"]))
    ordered_states = sorted(gold_states, key=lambda row: position(row["after_turn_id"]))
    state = _State()
    index = 0
    for gold in ordered_states:
        target = position(gold["after_turn_id"])
        while index < len(ordered_deltas) and position(ordered_deltas[index]["checkpoint"]) <= target:
            for delta in ordered_deltas[index]["gold_delta"]:
                errors.extend(state.apply(delta, units))
            index += 1
        replayed = state.snapshot()
        for bucket in LIVE_BUCKETS:
            expected = _normalize(gold.get(bucket))
            if replayed[bucket] != expected:
                errors.append(
                    f'{prefix}{gold["checkpoint"]}: replayed {bucket} {replayed[bucket]} '
                    f"but gold state records {expected}"
                )
        for retired in ("superseded", "retracted"):
            expected_retired = sorted(gold.get(retired, []))
            if replayed[retired] != expected_retired:
                errors.append(
                    f'{prefix}{gold["checkpoint"]}: replayed {retired} {replayed[retired]} '
                    f"but gold state records {expected_retired}"
                )
    return errors
