"""Adapter that puts Mem0 behind the benchmark's agent contract.

Mem0 is a memory layer, not an agent: it exposes `add()` and `search()` and has no
notion of a dialogue act or of a reply. The system under test is therefore a composite —
**Mem0 decides what is remembered, an LLM decides how to answer with what Mem0 returned**
— and this adapter's only job is to keep that division honest. It never decides what to
store, never rewrites a fact, and never reports an operation other than the one Mem0
actually emitted.

Why the mem0 version is part of the result
------------------------------------------
mem0ai 2.0.0 (2026-04) replaced the ADD/UPDATE/DELETE/NONE decision loop with an
append-only "additive extraction" pipeline: its system prompt states that its sole
operation is ADD, its history rows hardcode ``event: "ADD"``, and the old
`get_update_memory_messages` still ships but nothing imports it. So 2.x **cannot express
state revision at all**, while 0.1.x/1.0.x can. This adapter targets **1.0.x only**, and
the running version is part of `name`, because a Mem0 score without it is uninterpretable.

It is *not* version-portable, and running it against 2.x without changes would silently
mislead rather than fail: 2.x renamed the extraction hook to `custom_instructions` (which
appends to its own prompt instead of replacing it) and its config ignores unknown keys, so
`custom_fact_extraction_prompt` would be dropped without a word and `structured` mode would
quietly degrade to `stock`. `search()` also renamed `limit` to `top_k`. Supporting 2.x
means a version shim with assertions that the hook took effect — not a flag.

The store boundary
------------------
The runner owns the scoring store; Mem0 owns its own. This adapter *mirrors*: each event
Mem0 emits becomes exactly one benchmark operation, so the runner's store ends up
reflecting Mem0's state and every existing scorer applies unchanged. Retrieval is still
served by Mem0's own `search()` — that is the capability under test — and its hits are
mapped back to mirror record ids for `retrieved_memory_ids`.

`raw_events` keeps every decision Mem0 made, verbatim. Two reasons, both from
The report must show the framework's own decision distribution so
a reader can separate "the framework decided wrong" from "the translation lost it"; and
an alternative mapping can then be re-scored offline without paying for the run again.

Requires `mem0ai` and `openai` plus an API key; neither is a dependency of this package.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .llm_agent import EMPTY_TURN, load_dotenv

# Read by mem0 at import time. Two reasons to turn it off, and the first one is fatal
# rather than cosmetic: with telemetry on, every `Memory` instance also opens a second,
# *shared* embedded-Qdrant store at a hardcoded `~/.mem0/migrations_qdrant`, and embedded
# Qdrant allows one client per folder — so two episodes running concurrently kill each
# other with "Storage folder ... is already accessed by another instance". Per-instance
# isolation of the real vector store is not enough, because this one ignores the config.
# Second reason: a paid evaluation run should not be reporting itself to a third party.
os.environ.setdefault("MEM0_TELEMETRY", "false")

# --- the two prompts that make up the scaffold ---------------------------------------

# Replaces Mem0's fact-extraction system prompt only. The ADD/UPDATE/DELETE/NONE decision
# prompt is left stock, so Mem0 still makes every memory decision by itself; this
# constrains the surface form of a fact, not whether it is worth keeping. Whether it costs
# Mem0 any accuracy is measured, not assumed — see scripts/locomo_calibration.py, which
# runs LOCOMO with and without it.
SLOT_EXTRACTION_PROMPT = """You extract durable facts from a conversation.

Return JSON: {"facts": ["<slot> | <value>", ...]}

"facts" is a list of STRINGS. Never a list of objects: {"dog.name": "Bao"} is wrong and
will be discarded; "dog.name | Bao" is right.

Each fact is one string with exactly one "|" separator:
  - <slot> is a dotted name identifying what the fact is about, like
    "user.home_city" or "dog.name". Reuse a slot name from the list below whenever the
    fact belongs to one; invent a new one only for a genuinely new kind of fact.
  - <value> is the fact itself, as short as it can be while staying unambiguous.

Extract nothing for small talk, greetings, or anything that will not matter later.
Return {"facts": []} when there is nothing durable.
"""

# Appended to the extraction prompt each turn, listing the slots already in Mem0's own
# store. Mem0 shows existing memories to its *update-decision* prompt but not to its
# *extraction* prompt, so without this the extractor cannot reuse a slot name it has no
# way of seeing: a correction comes back as a new slot ("user.location | Bath") beside the
# stale one ("user.home_city | Bristol"), and the decision phase, seeing two different
# slots, reasonably calls it ADD rather than UPDATE. That would score Mem0 as unable to
# revise state when the real cause is an affordance the adapter withheld.
#
# Protocol §2.3 already grants exactly this list to a bare-LLM agent through
# `api.known_slots()`, so supplying it equalises the two systems rather than helping one.
# The list is read back out of Mem0's own memories, never out of the scoring mirror.
#
# The wording matters and was arrived at empirically: an earlier version that merely
# listed the slots "already in use" was read as a whitelist, and the extractor returned
# no facts at all for a turn introducing an unrelated topic. The list must be stated as
# a reuse aid and explicitly not a restriction, or it suppresses new facts.
SLOT_INVENTORY_TEMPLATE = """
These slot names already exist. If a new fact is about the same thing as one of them,
reuse that exact name so the fact can be recognised as an update:
{slots}

This list is NOT a restriction on what to extract. Facts about anything else matter just
as much — invent a new slot name for them and extract them as usual.
"""

# The answering half of the composite. Deliberately says nothing about storing: storage
# is Mem0's decision and this model is never asked for one.
ANSWER_SYSTEM_PROMPT = """You are a conversational assistant. Your long-term memory is
managed for you: the relevant records are supplied below, and you cannot write to it.

Return JSON with exactly these keys:
  assistant_text        your reply to the user, as plain text
  dialogue_act          {"type": "RESPOND" | "ASK_CLARIFICATION", "target_slots": [...]}
  used_memory_ids       ids of the supplied records you actually relied on

Ask for clarification only when answering the current request needs a fact that is not
in the records you were given. Answering with a value the user already invalidated is
the worst outcome. Otherwise answer normally.
"""

# Mem0 event -> benchmark operation. Faithful by default: Mem0's UPDATE overwrites the
# stored text and the old value stops being retrievable, which is precisely what the
# benchmark's UPDATE means (and what its Destructive Update Rate measures). Mapping it to
# SUPERSEDE would credit Mem0 with retaining a superseded value that its `search()` can no
# longer return. `MAPPING_GENEROUS` exists so that claim can be re-scored from a trace
# rather than argued about.
MAPPING_FAITHFUL = {"ADD": "ADD", "UPDATE": "UPDATE", "DELETE": "RETRACT", "NONE": "NOOP"}
MAPPING_GENEROUS = {"ADD": "ADD", "UPDATE": "SUPERSEDE", "DELETE": "RETRACT", "NONE": "NOOP"}

UNASSIGNED_SLOT = "unassigned"


def split_fact(text: str, slot_mode: str) -> Tuple[str, str]:
    """A Mem0 memory string as (slot, value).

    In `structured` mode the extraction prompt was asked for "<slot> | <value>"; a fact
    that comes back without the separator is *not* repaired here — guessing a slot would
    be the adapter doing memory work. It goes to `unassigned`, where it scores nothing
    and stays visible as an extraction failure in the run log.

    In `stock` mode Mem0 emits prose with no slot structure at all, so each distinct fact
    becomes its own slot. Slot-level state and retrieval are then unscoreable by
    construction — which is the honest result for a free-text memory system, not a bug to
    work around.
    """
    text = (text or "").strip()
    if slot_mode == "stock":
        # md5, not hash(): the builtin is salted per process, so slot names would differ
        # between two runs of the same episode and nothing would be comparable.
        digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
        return f"mem0.fact_{digest}", text
    slot, separator, value = text.partition("|")
    if not separator:
        return UNASSIGNED_SLOT, text
    return slot.strip() or UNASSIGNED_SLOT, value.strip()


class Mem0Memory:
    """Owns the Mem0 client. The one code path both the adapter and LOCOMO calibration use.

    Isolation is per instance and total: a private embedded-Qdrant directory, a private
    history database, and a fresh collection name. The default config shares
    `/tmp/qdrant` and `~/.mem0/history.db` across every process on the machine, which
    would let one episode's memories answer another episode's questions — and the
    counterfactual variants share a history prefix, so that leak would land exactly where
    it does the most damage.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        embedder: str = "text-embedding-3-small",
        slot_mode: str = "structured",
        namespace: str = "episode",
        slot_inventory: bool = True,
    ) -> None:
        self.model = model
        self.embedder = embedder
        self.slot_mode = slot_mode
        self.namespace = namespace
        # Two independent axes, deliberately not one setting. `slot_mode` decides whether
        # facts come back shaped as "<slot> | <value>" at all; `slot_inventory` decides
        # whether the extractor is shown the slot names already in Mem0's store. Binding
        # them together would make the approved bracket run — structured *without* the
        # inventory, to price what that one adapter choice is worth — unexpressible.
        self.slot_inventory = slot_inventory
        self._root: Optional[str] = None
        self._memory: Any = None
        self.raw_events: List[Dict[str, Any]] = []

    # --- lifecycle ---------------------------------------------------------

    @property
    def version(self) -> str:
        import mem0

        return getattr(mem0, "__version__", "unknown")

    SUPPORTED_VERSIONS = ("0.1.", "1.0.")

    def start(self) -> None:
        """Discard any previous store and build an empty one."""
        from mem0 import Memory

        # Refuse an unsupported version rather than degrade into one. On 2.x the
        # extraction hook below is silently ignored, so the run would complete, look
        # clean, and measure `stock` while the report said `structured`. Every failure
        # this adapter has hit so far has been of that shape; a loud stop is the fix.
        if not str(self.version).startswith(self.SUPPORTED_VERSIONS):
            raise RuntimeError(
                f"mem0ai {self.version} is not supported by this adapter (needs "
                f"{' or '.join(v + 'x' for v in self.SUPPORTED_VERSIONS)}). 2.x renamed "
                "the extraction hook and ignores unknown config keys, so `structured` "
                "mode would degrade to `stock` without any error. Supporting it needs a "
                "version shim that asserts the hook took effect; see docs/EVALUATION.md."
            )
        self.close()
        load_dotenv()
        self._root = tempfile.mkdtemp(prefix="mem0_bench_")
        self.user_id = f"{self.namespace}_{uuid.uuid4().hex[:8]}"
        config: Dict[str, Any] = {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": self.user_id,
                    "path": os.path.join(self._root, "qdrant"),
                    "embedding_model_dims": 1536,
                },
            },
            "llm": {"provider": "openai", "config": {"model": self.model, "temperature": 0}},
            "embedder": {"provider": "openai", "config": {"model": self.embedder}},
            "history_db_path": os.path.join(self._root, "history.db"),
        }
        if self.slot_mode == "structured":
            config["custom_fact_extraction_prompt"] = SLOT_EXTRACTION_PROMPT
        self._memory = Memory.from_config(config)
        self.raw_events = []

    def close(self) -> None:
        self._memory = None
        if self._root:
            shutil.rmtree(self._root, ignore_errors=True)
            self._root = None

    # --- the two operations under test -------------------------------------

    def _slot_inventory_names(self) -> List[str]:
        """Slot names present in Mem0's own store, for the extraction prompt."""
        response = self._memory.get_all(user_id=self.user_id, limit=1000)
        rows = response.get("results", []) if isinstance(response, dict) else []
        return sorted({split_fact(row.get("memory", ""), self.slot_mode)[0] for row in rows})

    def _refresh_extraction_prompt(self) -> None:
        """Re-read by Mem0 on every `add()`, so updating it here is enough."""
        if self.slot_mode != "structured" or not self.slot_inventory:
            return
        slots = self._slot_inventory_names()
        listing = "\n".join(f"  - {slot}" for slot in slots) if slots else "  (none yet)"
        self._memory.config.custom_fact_extraction_prompt = (
            SLOT_EXTRACTION_PROMPT + SLOT_INVENTORY_TEMPLATE.format(slots=listing)
        )

    def remember(self, messages: List[Dict[str, str]], turn_id: str = "") -> List[Dict[str, Any]]:
        """Hand Mem0 a turn and return its decisions verbatim.

        Every event is appended to `raw_events` before anything is translated, so the
        framework's own decision distribution survives independently of our mapping.
        """
        self._refresh_extraction_prompt()
        response = self._memory.add(messages, user_id=self.user_id)
        events = response.get("results", []) if isinstance(response, dict) else []
        for event in events:
            self.raw_events.append({"turn_id": turn_id, **event})
        return events

    def recall(self, query: str, limit: int) -> List[Dict[str, Any]]:
        """Mem0's own retrieval. Ranking is the framework's, the cap is the protocol's."""
        response = self._memory.search(query, user_id=self.user_id, limit=limit)
        return response.get("results", []) if isinstance(response, dict) else []

    def describe(self) -> Dict[str, Any]:
        """Configuration provenance for the run log. A score without this is unreadable."""
        return {
            "framework": "mem0",
            "version": self.version,
            "llm": self.model,
            "embedder": self.embedder,
            "vector_store": "qdrant (embedded, per-episode)",
            "slot_mode": self.slot_mode,
            "slot_inventory": self.slot_inventory and self.slot_mode == "structured",
            "custom_fact_extraction_prompt": self.slot_mode == "structured",
            "custom_update_memory_prompt": False,
        }


class Mem0Agent:
    """`--agent memory_dataset.eval.mem0_agent:Mem0Agent`.

    One instance per episode. `evaluate_agent` already builds a fresh one for the base
    episode and for each variant, and `reset()` rebuilds the Mem0 store on top of that, so
    no memory crosses an episode boundary by either route.
    """

    provider = "mem0"

    def __init__(
        self,
        model: Optional[str] = None,
        slot_mode: Optional[str] = None,
        mapping: Optional[Dict[str, str]] = None,
        slot_inventory: Optional[bool] = None,
        memory_model: Optional[str] = None,
    ) -> None:
        self.model = model or os.environ.get("MEM0_BENCH_MODEL", "gpt-4o-mini")
        # Two roles, previously one field. `model` answers; `memory_model` is the LLM
        # *inside* Mem0 doing extraction and the ADD/UPDATE/DELETE decision. Separating
        # them is what makes "is the slot collapse Mem0's pipeline or the LLM driving it?"
        # answerable: raise the memory model alone and the answering half — and therefore
        # every act and response metric — stays exactly where it was.
        self.memory_model = (
            memory_model or os.environ.get("MEM0_BENCH_MEMORY_MODEL") or self.model
        )
        self.slot_mode = slot_mode or os.environ.get("MEM0_BENCH_SLOT_MODE", "structured")
        if slot_inventory is None:
            slot_inventory = os.environ.get(
                "MEM0_BENCH_SLOT_INVENTORY", "true"
            ).lower() not in ("false", "0", "no")
        self.slot_inventory = slot_inventory
        self.mapping = mapping or MAPPING_FAITHFUL
        self.memory = Mem0Memory(
            model=self.memory_model, slot_mode=self.slot_mode, slot_inventory=slot_inventory
        )
        # The configuration is part of the system's identity, not a footnote: the same
        # framework and the same base model score differently under each, so two runs whose
        # names collide would be silently merged by the analysis.
        suffix = "" if self.slot_mode == "structured" and slot_inventory else (
            f"+{self.slot_mode}" + ("" if slot_inventory else "-noinv")
        )
        if self.memory_model != self.model:
            suffix += f"+mem={self.memory_model}"
        self.name = f"mem0-{self.memory.version}{suffix}:{self.model}"
        self.calls = 0
        self.failures: List[str] = []
        self._client: Any = None
        # mem0 record id -> the (slot, value) we mirrored it as.
        self._slot_of: Dict[str, Tuple[str, str]] = {}

    def reset(self) -> None:
        self.memory.start()
        self.calls = 0
        self.failures = []
        self._slot_of = {}

    # --- answering half ----------------------------------------------------

    def _openai(self):
        from openai import OpenAI

        if self._client is None:
            load_dotenv()
            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        return self._client

    def _answer(self, context: Any, hits: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Decide act and reply from the records Mem0 returned. No storage decision here."""
        prompt = json.dumps(
            {
                "session_date": context.session_date,
                "recent_turns": [
                    {"speaker": turn["speaker"], "text": turn["text"]}
                    for turn in context.recent_turns
                ],
                "current_user_turn": context.turn["text"],
                "memory_records": [
                    {"id": hit.get("id"), "memory": hit.get("memory")} for hit in hits
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        response = self._openai().chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return json.loads(response.choices[0].message.content or "{}")

    # --- mirroring ---------------------------------------------------------

    def _operations(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Mem0 events -> benchmark operations, one for one.

        An event Mem0 never emits produces an operation we never emit; that asymmetry is
        the measurement, so nothing here invents a missing operation.
        """
        operations = []
        for event in events:
            op = self.mapping.get(str(event.get("event", "")).upper())
            if op is None:
                self.failures.append(f"unmapped mem0 event {event.get('event')!r}")
                continue
            slot, value = split_fact(event.get("memory", ""), self.slot_mode)
            operation: Dict[str, Any] = {"op": op, "target": slot, "value": value}
            if op == "NOOP":
                operation = {"op": "NOOP"}
            operations.append(operation)
            self._slot_of[str(event.get("id"))] = (slot, value)
        return operations

    def _record_ids(self, hits: List[Dict[str, Any]], api: Any) -> List[str]:
        """Map Mem0's hits onto mirror record ids, by the (slot, value) they share.

        The adapter never sees the id the store assigns — it only learns it by reading the
        mirror back — so this resolves on the next turn's view of the store. A hit written
        during the current turn is not yet in the mirror and is simply absent, which is
        correct: it was not retrieved, it was just created.
        """
        index = {(row["slot"], str(row["value"])): row["record_id"] for row in api.search()}
        ids = []
        for hit in hits:
            key = self._slot_of.get(str(hit.get("id")))
            if key and (key[0], str(key[1])) in index:
                ids.append(index[(key[0], str(key[1]))])
        return ids

    # --- the contract ------------------------------------------------------

    def observe(self, context: Any, api: Any) -> Dict[str, Any]:
        """Recall, answer, then remember — in that order.

        Recall precedes the write so the turn's own fact cannot be retrieved as though it
        had been known all along, which is the whole point of an online memory test.
        """
        self.calls += 1
        try:
            # `max_retrieved_per_turn`, not the `max_retrieved_records_per_turn` spelling
            # used in runtime_limits.yaml — MemoryAPI.budget renames it.
            limit = api.budget["max_retrieved_per_turn"]
            hits = self.memory.recall(context.turn["text"], limit)
            answer = self._answer(context, hits)
            retrieved = self._record_ids(hits, api)

            messages = [{"role": "user", "content": context.turn["text"]}]
            previous = [t for t in context.recent_turns if t["speaker"] != "user"]
            if previous:
                messages.insert(0, {"role": "assistant", "content": previous[-1]["text"]})
            events = self.memory.remember(messages, context.turn["turn_id"])

            act = answer.get("dialogue_act")
            if not isinstance(act, dict) or act.get("type") not in (
                "RESPOND",
                "ASK_CLARIFICATION",
            ):
                act = {"type": "RESPOND", "target_slots": []}
            text = answer.get("assistant_text")
            return {
                "assistant_text": str(text) if isinstance(text, str) else "",
                "dialogue_act": {
                    "type": act["type"],
                    "target_slots": [
                        str(s) for s in (act.get("target_slots") or []) if isinstance(s, str)
                    ],
                },
                "memory_operations": self._operations(events),
                "retrieved_memory_ids": retrieved,
            }
        except Exception as exc:  # noqa: BLE001 - a bad turn must not kill a paid run
            self.failures.append(
                f'{context.turn["turn_id"]}: {type(exc).__name__}: {exc}'
            )
            return dict(EMPTY_TURN)


class Mem0NoInventoryAgent(Mem0Agent):
    """The bracket arm: slot-formatted facts, but the extractor is not shown existing slots.

    Withholding the inventory and supplying it are wrong in opposite directions, and
    neither is the neutral choice. Without it, slot names drift between turns
    (`user.home_city` becomes `user.location.current_city`), so a correction lands in a new
    slot and Mem0 can never emit UPDATE — its ability to revise state is understated. With
    it, an unrelated new fact gets crammed into the nearest existing slot
    (`dog.breed | herding`), manufacturing destructive updates that Mem0 did not really
    intend. Running both brackets the framework's true score between two adapter choices,
    which is more honest than picking one and calling it correct.
    """

    def __init__(self, model: Optional[str] = None) -> None:
        super().__init__(model=model, slot_mode="structured", slot_inventory=False)


class Mem0StockAgent(Mem0Agent):
    """Mem0 with its own extraction prompt: free-text facts, no slots.

    Included for completeness rather than for the main comparison. With no slot structure
    every fact becomes its own synthetic slot, so slot-level state and retrieval score
    near zero by construction — a correct result for a free-text memory system, but not
    an informative one on this corpus.
    """

    def __init__(self, model: Optional[str] = None) -> None:
        super().__init__(model=model, slot_mode="stock")
