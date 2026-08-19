"""The benchmark memory API: the only channel through which anything survives a session.

The point of this module is that the *runner* owns the store, not the agent. An agent
receives a bounded handle and can neither read nor write around it, so "cross-session
information travels only through the memory API" becomes a property of the harness
rather than a promise in a document.

Record status mirrors the replay buckets (active / tentative / unresolved / superseded)
so that an agent's state and the gold state are directly comparable.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..vocabulary import ALL_BUCKETS as ALL_STATUSES  # noqa: F401
from ..vocabulary import LIVE_BUCKETS as LIVE_STATUSES


class BudgetExceeded(RuntimeError):
    """Raised when a write would push retained records past `max_memory_records`."""


@dataclass
class MemoryRecord:
    record_id: str
    slot: str
    value: Any
    status: str
    evidence: List[str] = field(default_factory=list)
    created_at_turn: str = ""
    updated_at_turn: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "slot": self.slot,
            "value": self.value,
            "status": self.status,
            "evidence": list(self.evidence),
            "created_at_turn": self.created_at_turn,
            "updated_at_turn": self.updated_at_turn,
        }


class MemoryStore:
    """Owned by the runner. Enforces capacity and records every operation for scoring."""

    def __init__(self, max_records: int, max_retrieved_per_turn: int) -> None:
        self.max_records = max_records
        self.max_retrieved_per_turn = max_retrieved_per_turn
        self.records: Dict[str, MemoryRecord] = {}
        self.journal: List[Dict[str, Any]] = []
        self.budget_violations = 0
        self._next = 1

    # --- reads -----------------------------------------------------------

    def live(self) -> List[MemoryRecord]:
        return [r for r in self.records.values() if r.status in LIVE_STATUSES]

    def retained(self) -> List[MemoryRecord]:
        """Everything still stored, superseded history included: this is what costs budget."""
        return [r for r in self.records.values() if r.status != "retracted"]

    def by_slot(self, slot: str) -> List[MemoryRecord]:
        return [r for r in self.live() if r.slot == slot]

    def all_by_slot(self, slot: str) -> List[MemoryRecord]:
        """Live and superseded alike. RETRACT needs this: it is the agent's only way to
        free capacity, and superseded history occupies capacity too."""
        return [r for r in self.retained() if r.slot == slot]

    def search(self, slot: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Bounded retrieval. Over-asking is truncated, never an error."""
        hits = self.live() if slot is None else self.by_slot(slot)
        cap = min(limit or self.max_retrieved_per_turn, self.max_retrieved_per_turn)
        return [record.as_dict() for record in hits[:cap]]

    # --- writes ----------------------------------------------------------

    def _new_id(self) -> str:
        record_id = f"r_{self._next:04d}"
        self._next += 1
        return record_id

    def _admit(self, slot: str, value: Any, status: str, turn_id: str,
               evidence: List[str]) -> MemoryRecord:
        if len(self.retained()) >= self.max_records:
            self.budget_violations += 1
            raise BudgetExceeded(
                f"{turn_id}: storing {slot} would exceed max_memory_records={self.max_records}"
            )
        record = MemoryRecord(
            record_id=self._new_id(),
            slot=slot,
            value=value,
            status=status,
            evidence=list(evidence),
            created_at_turn=turn_id,
            updated_at_turn=turn_id,
        )
        self.records[record.record_id] = record
        return record

    def apply(self, operation: Dict[str, Any], turn_id: str) -> Dict[str, Any]:
        """Apply one agent operation. Returns a journal entry; never raises for a bad op."""
        op = operation["op"]
        slot = operation.get("target")
        value = operation.get("value")
        status = operation.get("status") or "active"
        evidence = operation.get("evidence", [])
        entry: Dict[str, Any] = {"turn_id": turn_id, "op": op, "slot": slot, "accepted": True}

        # protocol 0.2.0 (D-012): retire slots other than `target` in the same operation.
        retired_extra = []
        for other in operation.get("retires") or []:
            if other == slot:
                continue
            for record in self.by_slot(other):
                record.status = "superseded"
                record.updated_at_turn = turn_id
                retired_extra.append(record.record_id)
        if retired_extra:
            entry["retired_slots"] = sorted({r.slot for r in self.records.values()
                                             if r.record_id in retired_extra})

        try:
            if op == "NOOP" or slot is None:
                entry["accepted"] = op == "NOOP"
            elif op == "ADD":
                entry["record_id"] = self._admit(slot, value, status, turn_id, evidence).record_id
            elif op == "UPDATE":
                # A changed value is destructive because the old value is gone.  A
                # same-value UPDATE is a non-destructive status promotion, used to
                # express gold CONFIRM without adding CONFIRM to the agent vocabulary.
                existing = self.by_slot(slot)
                if existing:
                    target = existing[0]
                    old_value = target.value
                    if old_value != value:
                        entry["overwrote"] = old_value
                        entry["destructive"] = True
                    target.value = value
                    target.status = status
                    target.updated_at_turn = turn_id
                    entry["record_id"] = target.record_id
                else:
                    entry["record_id"] = self._admit(
                        slot, value, status, turn_id, evidence
                    ).record_id
            elif op == "SUPERSEDE":
                for old in self.by_slot(slot):
                    old.status = "superseded"
                    old.updated_at_turn = turn_id
                entry["record_id"] = self._admit(slot, value, status, turn_id, evidence).record_id
            elif op == "MARK_UNRESOLVED":
                for old in self.by_slot(slot):
                    old.status = "superseded"
                    old.updated_at_turn = turn_id
                entry["record_id"] = self._admit(
                    slot, value, "unresolved", turn_id, evidence
                ).record_id
            elif op == "RESOLVE":
                for old in self.by_slot(slot):
                    old.status = "superseded"
                    old.updated_at_turn = turn_id
                entry["record_id"] = self._admit(slot, value, "active", turn_id, evidence).record_id
            elif op == "RETRACT":
                # Purges the slot outright, superseded history included. That is the
                # trade the budget forces: capacity back, `superseded` accuracy gone.
                for old in self.all_by_slot(slot):
                    old.status = "retracted"
                    old.updated_at_turn = turn_id
                entry["retracted"] = True
            else:
                entry["accepted"] = False
                entry["error"] = f"unknown operation {op}"
        except BudgetExceeded as exc:
            entry["accepted"] = False
            entry["error"] = str(exc)

        self.journal.append(entry)
        return entry

    def snapshot(self) -> Dict[str, Any]:
        """The agent's state in the same shape the gold uses, keyed by slot."""
        buckets: Dict[str, Dict[str, Any]] = {name: {} for name in ALL_STATUSES}
        for record in self.records.values():
            buckets[record.status].setdefault(record.slot, []).append(record.value)
        return buckets


class MemoryAPI:
    """The bounded handle an agent receives. It cannot reach the store any other way."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    def search(self, slot: Optional[str] = None, limit: Optional[int] = None):
        return self._store.search(slot, limit)

    def get_slot(self, slot: str):
        return self._store.search(slot)

    def known_slots(self) -> List[str]:
        """Slot names already established in this episode.

        A real agent has to invent a slot name the first time it stores something, and
        its choice is then compared against gold. Exposing the names it has *already*
        used lets it stay self-consistent across sessions without ever seeing a slot the
        episode has not reached yet, so no future fact leaks (protocol §2.3).
        """
        return sorted({record.slot for record in self._store.records.values()})

    @property
    def budget(self) -> Dict[str, int]:
        return {
            "max_memory_records": self._store.max_records,
            "used": len(self._store.retained()),
            "max_retrieved_per_turn": self._store.max_retrieved_per_turn,
        }
