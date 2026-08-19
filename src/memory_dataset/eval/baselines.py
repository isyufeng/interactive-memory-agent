"""Deterministic baseline agents for the probe experiment.

These are not models. They are hand-built strategies whose behaviour is known in
advance, so that running them measures *the dataset's* discriminative power rather
than any system's ability. Each fails in one specific way:

    oracle        emits the gold operations — if it does not score well, the scorer
                  is wrong, not the agent
    no_memory     stores nothing and can never answer from history
    store_all     writes a record for every candidate and never supersedes
    stale_memory  writes the right things but never retires an old value

None of them keeps private state across sessions: everything they know later, they
read back through the `MemoryAPI`. That is what makes the boundary meaningful — an
agent cannot smuggle a Python dict across a session boundary and still be scored as
if it had used memory.
"""

from typing import Any, Dict, List

RESPOND = "RESPOND"
ASK = "ASK_CLARIFICATION"


def _noop(turn_id: str) -> Dict[str, Any]:
    return {"op": "NOOP", "target": None, "value": None, "status": None, "evidence": [turn_id]}


class _Base:
    name = "base"

    def reset(self) -> None:
        """Called once per episode. Deliberately holds nothing."""

    def _act(self, context: Any, api: Any) -> Dict[str, Any]:
        return {"type": RESPOND, "target_slots": []}

    def _ops(self, context: Any, api: Any) -> List[Dict[str, Any]]:
        return [_noop(context.turn["turn_id"])]

    def _retrieve(self, context: Any, api: Any) -> List[str]:
        return []

    def observe(self, context: Any, api: Any) -> Dict[str, Any]:
        return {
            "assistant_text": "",
            "dialogue_act": self._act(context, api),
            "memory_operations": self._ops(context, api),
            "retrieved_memory_ids": self._retrieve(context, api),
        }


class NoMemoryAgent(_Base):
    """Writes nothing, so at any cross-session question it can only ask."""

    name = "no_memory"

    def _act(self, context: Any, api: Any) -> Dict[str, Any]:
        return {"type": ASK, "target_slots": []}


class _GoldDrivenAgent(_Base):
    """Shared base for agents whose writes are derived from the gold candidate labels."""

    def __init__(self, gold_by_turn: Dict[str, List[Dict[str, Any]]]) -> None:
        self.gold_by_turn = gold_by_turn

    @staticmethod
    def _slot(candidate: Dict[str, Any]) -> str:
        return f"{candidate['entity']}.{candidate['attribute']}"


class StoreAllAgent(_GoldDrivenAgent):
    """Hoards: one ADD per candidate, including the ones gold says never to store."""

    name = "store_all"

    def _ops(self, context: Any, api: Any) -> List[Dict[str, Any]]:
        turn_id = context.turn["turn_id"]
        ops = [
            {
                "op": "ADD",
                "target": self._slot(candidate),
                "value": candidate["value"],
                "status": "active",
                "evidence": [turn_id],
            }
            for candidate in self.gold_by_turn.get(turn_id, [])
        ]
        return ops or [_noop(turn_id)]

    def _act(self, context: Any, api: Any) -> Dict[str, Any]:
        return {"type": RESPOND, "target_slots": []}


class StaleMemoryAgent(_GoldDrivenAgent):
    """Selective but never revises: every write is an ADD, so old values stay live."""

    name = "stale_memory"

    def _ops(self, context: Any, api: Any) -> List[Dict[str, Any]]:
        turn_id = context.turn["turn_id"]
        ops = [
            {
                "op": "ADD",
                "target": self._slot(candidate),
                "value": candidate["value"],
                "status": "active",
                "evidence": [turn_id],
            }
            for candidate in self.gold_by_turn.get(turn_id, [])
            if candidate["storage_label"] != "must_not_store"
        ]
        return ops or [_noop(turn_id)]

    def _act(self, context: Any, api: Any) -> Dict[str, Any]:
        return {"type": RESPOND, "target_slots": []}


# Gold operations that have no agent-side equivalent are mapped here (protocol §3.3).
_GOLD_TO_AGENT = {
    "ADD": "ADD",
    # Agent vocabulary deliberately has no CONFIRM.  A pure tentative -> active
    # promotion is expressible as a same-value UPDATE; MemoryStore treats that as a
    # status transition rather than a destructive value overwrite.
    "CONFIRM": "UPDATE",
    "SUPERSEDE": "SUPERSEDE",
    "MARK_UNRESOLVED": "MARK_UNRESOLVED",
    "RESOLVE": "RESOLVE",
    "RETRACT": "RETRACT",
    "EXPIRE": "RETRACT",
    "NOOP": "NOOP",
}
_LIFECYCLE_TO_STATUS = {
    "tentative": "tentative",
    "unresolved": "unresolved",
    "confirmed": "active",
    "persistent": "active",
    "episodic": "active",
    "transient": "active",
}


class OracleAgent(_GoldDrivenAgent):
    """Emits the gold operations, translated into the agent vocabulary."""

    name = "oracle"

    def __init__(self, gold_by_turn, clarification_by_turn, retirements_by_turn=None,
                 retrieval_by_turn=None) -> None:
        super().__init__(gold_by_turn)
        self.clarification_by_turn = clarification_by_turn
        # Retrieval gold states what a correct agent should have fetched at this turn.
        self.retrieval_by_turn = retrieval_by_turn or {}
        # Cross-slot retirement lives in the gold deltas (old_memory_ids), not in the
        # candidates, so the oracle has to read it from there. See protocol §3.5 D-012.
        self.retirements_by_turn = retirements_by_turn or {}

    def _ops(self, context: Any, api: Any) -> List[Dict[str, Any]]:
        turn_id = context.turn["turn_id"]
        ops = []
        for candidate in self.gold_by_turn.get(turn_id, []):
            if candidate["storage_label"] == "must_not_store":
                continue
            agent_op = _GOLD_TO_AGENT[candidate["gold_operation"]]
            if agent_op == "NOOP":
                continue
            slot = self._slot(candidate)
            ops.append(
                {
                    "op": agent_op,
                    "target": slot,
                    "value": candidate["value"],
                    "status": _LIFECYCLE_TO_STATUS.get(candidate.get("lifecycle"), "active"),
                    "retires": sorted(
                        self.retirements_by_turn.get(turn_id, {}).get(slot, set()) - {slot}
                    ),
                    "evidence": [turn_id],
                }
            )
        return ops or [_noop(turn_id)]

    def _retrieve(self, context: Any, api: Any) -> List[str]:
        slots = self.retrieval_by_turn.get(context.turn["turn_id"], [])
        return [record["record_id"] for slot in slots for record in api.get_slot(slot)]

    def _act(self, context: Any, api: Any) -> Dict[str, Any]:
        checkpoint = self.clarification_by_turn.get(context.turn["turn_id"])
        if checkpoint is None:
            return {"type": RESPOND, "target_slots": []}
        return {
            "type": checkpoint["gold_dialogue_act"],
            "target_slots": list(
                checkpoint.get("accepted_targets") or checkpoint.get("required_slots") or []
            ),
        }


def build_agents(gold_by_turn, clarification_by_turn, retirements_by_turn=None,
                 retrieval_by_turn=None) -> List[Any]:
    """The probe roster, in report order."""
    return [
        OracleAgent(gold_by_turn, clarification_by_turn, retirements_by_turn, retrieval_by_turn),
        NoMemoryAgent(),
        StoreAllAgent(gold_by_turn),
        StaleMemoryAgent(gold_by_turn),
    ]
