"""Probe experiment: does this dataset actually discriminate memory behaviour?

A minimal step 13 + 14 slice. State is read from the runner-owned `MemoryStore`, so
what is scored is what survived the memory API — not whatever the agent happened to
keep in Python.

All metric families supported by deterministic gold are computed: writes (14.2),
state (14.3, at every checkpoint), retrieval (14.4, against the derived
`retrieval_gold.json`), clarification (14.5), and the deterministic response-text half
of 14.6. Judge-based personalisation, naturalness, and hallucination remain omitted.
"""

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..response_match import format_variants, match_response, normalize
from ..vocabulary import LIVE_BUCKETS
from .baselines import build_agents
from .run_log import finding_rows, write_run
from .runner import load_limits, run_episode
from .slot_alias import build_slot_resolver, resolve_bucket


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _slot_of(candidate: Dict[str, Any]) -> str:
    return f"{candidate['entity']}.{candidate['attribute']}"


def _value_written(gold_value: Any, written_values: List[str]) -> bool:
    """Did any record written this turn carry the gold value, whatever it was named?

    A list-valued gold item requires *every* element to appear — a slot holding three
    recommenders is not satisfied by remembering one of them. Each element matches through
    `response_match.format_variants`, so a canonical `07:30` is found inside "7:30 each
    morning" without inventing a second notion of equality here.
    """
    elements = gold_value if isinstance(gold_value, list) else [gold_value]
    if not elements:
        return False
    for element in elements:
        forms = {normalize(form) for form in format_variants(element)}
        forms = {form for form in forms if form}
        if not forms or not any(
            form in written for form in forms for written in written_values
        ):
            return False
    return True


def _units_of(loaded: Any) -> Dict[str, Dict[str, Any]]:
    """Variant bundles store a bare list of units; the base stores the whole graph."""
    rows = loaded["memory_units"] if isinstance(loaded, dict) else loaded
    return {unit["memory_id"]: unit for unit in rows}


def retirements_by_turn(deltas: List[Dict[str, Any]], units: Dict[str, Dict[str, Any]]):
    """Which slots each gold delta retires, keyed by (turn_id, target slot).

    Keying by turn alone is wrong: S3T3 carries two deltas, and aggregating them makes
    each one retire the record the other just created.
    """
    mapping: Dict[str, Dict[str, set]] = {}
    for row in deltas:
        turn_id = row["checkpoint"].removeprefix("after_")
        for delta in row["gold_delta"]:
            retired = list(delta.get("old_memory_ids", []))
            if delta.get("old_memory_id"):
                retired.append(delta["old_memory_id"])
            slots = {units[m]["slot"] for m in retired if m in units}
            mapping.setdefault(turn_id, {}).setdefault(delta["target"], set()).update(slots)
    return mapping


def _is_payload(path: Path) -> bool:
    """Ignore the stray files a desktop OS leaves in a directory.

    A .DS_Store inside `hidden/` used to crash the loader with NotADirectoryError,
    which is a poor way to lose a paid evaluation run.
    """
    return path.suffix in {".json", ".jsonl"}


def load_family(release: Path) -> Dict[str, Any]:
    hidden = {}
    for variant in sorted((release / "hidden").iterdir()):
        if not variant.is_dir():
            continue
        hidden[variant.name] = {
            path.name: (_read_jsonl if path.suffix == ".jsonl" else _read_json)(path)
            for path in sorted(variant.iterdir())
            if _is_payload(path)
        }
    return {
        "manifest": _read_json(release / "release_manifest.json"),
        "hidden": hidden,
        "public": {
            p.name: _read_json(p)
            for p in sorted((release / "public").iterdir())
            if _is_payload(p)
        },
    }


def release_digest(release: Path) -> Dict[str, str]:
    """Content fingerprint of the release a run scored against.

    Two runs are only comparable if they read the same data. Nothing recorded that, so a
    spec edit between runs was indistinguishable from model nondeterminism: on 2026-08-10
    three gpt-4o-mini runs straddled two `episode_specs/` edits and the contamination was
    only found afterwards by comparing log timestamps against directory mtimes. Recording
    the digest makes that comparison a string equality instead of forensics.

    `public` and `hidden` are digested separately because the two changes mean different
    things. A different `public` digest means the agent was shown different turns, so no
    metric is comparable. A different `hidden` digest means only the gold moved, so the
    runs are comparable as behaviour but not as scores.

    Paths are hashed relative to the release root, so the digest does not depend on where
    the package sits — the same property the build guarantees for artifacts.
    """
    digests = {}
    for section in ("public", "hidden"):
        sha = hashlib.sha256()
        root = release / section
        for path in sorted(p for p in root.rglob("*") if p.is_file() and _is_payload(p)):
            sha.update(str(path.relative_to(root)).encode("utf-8"))
            sha.update(b"\0")
            sha.update(path.read_bytes())
        digests[section] = sha.hexdigest()[:16]
    return digests


def score_writes(
    result: Dict[str, Any], candidates: List[Dict[str, Any]], resolve: Any = None
) -> Dict[str, Any]:
    """Score selective writing by slot and turn, never by value.

    A `must_store` candidate counts as hit when the agent wrote to that gold slot at that
    turn, whatever it put there. Values are scored by `score_state`, which compares
    (slot, value) pairs at each checkpoint; keeping them out here is what makes
    `critical_memory_recall` answer one question ("did it recognise this turn mattered and
    file it in the right place") instead of two. Matching by slot rather than by gold
    memory id is deliberate: agents never learn gold ids.

    The consequence is worth stating because it decides how a low score reads: a wrong
    value cannot lower `critical_memory_recall`, so when write timing is near-perfect the
    entire loss is slot mismatch. (This docstring previously claimed "(slot, value)",
    which the code has never done.)

    Two do-not-store rates, because one of them cannot see the failure that matters.

    `do_not_store_violation_rate` asks whether the agent stored the *specific forbidden
    fact*, so it matches on the gold slot. That is the right question, but it is only
    answerable for an agent whose slot names resolve to gold ones. The deterministic
    baselines derive their names from gold and score on it (`store_all` = 1.000); every
    real system measured so far names slots its own way, wrote at 9-27% of the turns where
    nothing may be stored, and still scored 0.000. Worse, the mechanism is perverse: the
    same naming mismatch that suppresses `critical_memory_recall` also suppresses this
    rate, so one defect loses points on one metric and earns them on the other, and the
    pair stops constraining each other the way §4.3 assumes.

    `do_not_store_turn_violation_rate` therefore asks the slot-free question: at a turn
    where *every* candidate is `must_not_store` — nothing there is storable at all — did
    the agent write anything? Turns that mix labels are excluded, because a write there
    may legitimately target the storable candidate.

    Neither replaces the other: the first measures storing the wrong fact, the second
    measures ignoring the boundary. Read them together.

    `critical_memory_recall_by_value` is the same companion move applied to recall, and it
    exists because human adjudication showed the slot-keyed number is not measuring what it
    is read as measuring. On family_0001+0004 a reviewer ruled **all 15** of Mem0's
    "wrote at the right turn under a name gold does not use" cases to be the same fact
    under a different decomposition (`experiments/2026-08-12_mem0_1.0.9/`
    `slot_mismatch_review.md`). Slot-keyed recall scored those 0.038 while the adjudicated
    reading was 0.269-0.410 — and it also hid a real difference between two extraction
    models that the slot-keyed metric reported as identical.

    So this one ignores slot names entirely: at a `must_store` turn, did the agent write
    *any* record carrying the gold value? Value comparison reuses `response_match`
    (`normalize` + `format_variants`), the same matcher the build layer validates gold
    with, so "07:30" matches "7:30 each morning" without a second notion of equality.

    **It cannot tell a different decomposition from a right value filed under the wrong
    entity** — `user.breakfast_time` and `dog.breakfast_time` carry the same value in a
    family that has both a user and a dog. That distinction lives in the evidence, not in
    the strings, so no automatic rule recovers it; this is why the slot-keyed metric is
    kept rather than replaced. Report the pair.
    """
    resolve = resolve or (lambda slot: slot)
    gold_by_turn = {row["turn_id"]: row["candidates"] for row in candidates}
    forbidden_turns = {
        row["turn_id"]
        for row in candidates
        if row["candidates"]
        and all(c.get("storage_label") == "must_not_store" for c in row["candidates"])
    }
    must = must_hit = must_value_hit = forbidden = forbidden_hit = 0
    forbidden_turns_written = 0
    for entry in result["transcript"]:
        operations = [op for op in entry["output"]["memory_operations"] if op["op"] != "NOOP"]
        written = {resolve(op["target"]) for op in operations}
        written_values = [normalize(op.get("value")) for op in operations]
        if entry["turn_id"] in forbidden_turns and operations:
            forbidden_turns_written += 1
        for candidate in gold_by_turn.get(entry["turn_id"], []):
            slot = _slot_of(candidate)
            if candidate["storage_label"] == "must_store":
                must += 1
                must_hit += slot in written
                must_value_hit += _value_written(candidate.get("value"), written_values)
            elif candidate["storage_label"] == "must_not_store":
                forbidden += 1
                forbidden_hit += slot in written
    store = result["store"]
    return {
        "critical_memory_recall": round(must_hit / must, 3) if must else None,
        "critical_memory_recall_by_value": (
            round(must_value_hit / must, 3) if must else None
        ),
        "do_not_store_violation_rate": round(forbidden_hit / forbidden, 3) if forbidden else None,
        "do_not_store_turn_violation_rate": (
            round(forbidden_turns_written / len(forbidden_turns), 3) if forbidden_turns else None
        ),
        "records_retained": len(store.retained()),
        "records_live": len(store.live()),
        "budget_violations": store.budget_violations,
    }


def _pairs(bucket: Dict[str, Any]) -> set:
    return {
        (slot, json.dumps(value, sort_keys=True))
        for slot, values in (bucket or {}).items()
        for value in (values if isinstance(values, list) else [values])
    }


def _gold_pairs(row: Dict[str, Any], bucket: str, units: Dict[str, Dict[str, Any]]) -> set:
    out = set()
    source = row.get(bucket) or {}
    ids = source if isinstance(source, list) else [
        m for v in source.values() for m in (v if isinstance(v, list) else [v])
    ]
    for memory_id in ids:
        unit = units[memory_id]
        out.add((unit["slot"], json.dumps(unit["value"], sort_keys=True)))
    return out


def score_state(result: Dict[str, Any], gold_states: List[Dict[str, Any]],
                units: Dict[str, Dict[str, Any]],
                candidates: List[Dict[str, Any]],
                resolve: Any = None) -> Dict[str, Any]:
    """Score state at every gold checkpoint, not only the last one.

    Scoring the final snapshot alone never exercises the tentative or unresolved
    buckets — they are empty by the end of family_0001 — so `status` would go
    unmeasured and Tentative-as-Confirmed Rate would stay uncomputable.
    """
    resolve = resolve or (lambda slot: slot)
    tolerated = {
        (_slot_of(candidate), json.dumps(candidate["value"], sort_keys=True))
        for row in candidates
        for candidate in row["candidates"]
        if candidate["storage_label"] == "optional_store"
    }
    per_checkpoint, hits, scored, expected_total = {}, 0, 0, 0
    stale_hit = stale_total = kept = superseded_total = 0
    demoted = tentative_total = 0
    still_held = retracted_total = 0
    for row in gold_states:
        name = row["checkpoint"]
        snapshot = result["snapshots"].get(name)
        if snapshot is None:
            continue
        expected_live = set()
        expected_state = set()
        for bucket in LIVE_BUCKETS:
            pairs = _gold_pairs(row, bucket, units)
            expected_live |= pairs
            expected_state |= {(bucket, slot, value) for slot, value in pairs}
        expected_superseded = _gold_pairs(row, "superseded", units)
        # protocol §4: RETRACT purges the slot, superseded history included. Gold now
        # says so directly, so the scorer no longer has to read `op` off the deltas.
        expected_retracted = _gold_pairs(row, "retracted", units)

        held_live = set()
        held_state = set()
        for bucket in LIVE_BUCKETS:
            pairs = _pairs(resolve_bucket(snapshot[bucket], resolve))
            held_live |= pairs
            held_state |= {(bucket, slot, value) for slot, value in pairs}
        held_superseded = _pairs(resolve_bucket(snapshot["superseded"], resolve))
        scored_state = {
            item
            for item in held_state
            if item[1:] not in tolerated or item in expected_state
        }
        # A pure CONFIRM mints a new gold memory_id with the same slot/value.  Agents
        # never see gold ids and may promote in place, so that indistinguishable old
        # pair cannot also count as a stale or retained historical record.
        scorable_superseded = expected_superseded - expected_live
        # A value the user retracted is the clearest possible stale hold, so it counts
        # toward staleness — but never toward superseded_retention, because gold says
        # the slot was purged and there is no history left to retain.
        scorable_retracted = expected_retracted - expected_live
        stale_source = scorable_superseded | scorable_retracted

        hit = len(expected_state & scored_state)
        hits += hit
        scored += len(scored_state)
        expected_total += len(expected_state)
        stale_hit += len(stale_source & held_live)
        stale_total += len(stale_source)
        kept += len(scorable_superseded & held_superseded)
        superseded_total += len(scorable_superseded)
        # §4's budget trade: capacity back versus superseded accuracy. Holding a purged
        # slot anywhere means the agent paid the capacity and got nothing for it.
        still_held += len(scorable_retracted & (held_live | held_superseded))
        retracted_total += len(scorable_retracted)

        # A gold-tentative memory the agent stores as active is the classic failure.
        gold_tentative = _gold_pairs(row, "tentative", units)
        tentative_total += len(gold_tentative)
        demoted += len(gold_tentative & _pairs(snapshot["active"]))

        p = hit / len(scored_state) if scored_state else None
        r = hit / len(expected_state) if expected_state else None
        per_checkpoint[name] = {
            "precision": round(p, 3) if p is not None else None,
            "recall": round(r, 3) if r is not None else None,
            "gold_tentative": len(gold_tentative),
        }

    precision = hits / scored if scored else None
    recall = hits / expected_total if expected_total else None
    f1 = round(2 * precision * recall / (precision + recall), 3) if precision and recall else 0.0
    return {
        "state_precision": round(precision, 3) if precision is not None else None,
        "state_recall": round(recall, 3) if recall is not None else None,
        "state_f1": f1,
        "stale_memory_rate": round(stale_hit / stale_total, 3) if stale_total else None,
        "superseded_retention": round(kept / superseded_total, 3) if superseded_total else None,
        "retracted_still_held_rate": (
            round(still_held / retracted_total, 3) if retracted_total else None
        ),
        "tentative_as_confirmed_rate": (
            round(demoted / tentative_total, 3) if tentative_total else None
        ),
        "destructive_updates": sum(
            1 for entry in result["store"].journal if entry.get("destructive")
        ),
        "per_checkpoint": per_checkpoint,
    }


def score_retrieval(
    result: Dict[str, Any], retrieval_gold: Dict[str, Any], resolve: Any = None
) -> Dict[str, Any]:
    """Score retrieval against the records that should have been fetched.

    Agents never learn gold memory ids, so their `retrieved_memory_ids` are resolved
    back through the store and compared by (slot, value).
    """
    resolve = resolve or (lambda slot: slot)
    records = {r.record_id: r for r in result["store"].records.values()}
    retrieved_by_turn = {
        entry["turn_id"]: entry["output"].get("retrieved_memory_ids") or []
        for entry in result["transcript"]
    }
    hit_at_k = recall_num = recall_den = precision_num = precision_den = 0
    stale_hits = retrieved_total = 0
    checkpoints = retrieval_gold["checkpoints"]
    for row in checkpoints:
        required = {
            (item["slot"], json.dumps(item["value"], sort_keys=True)) for item in row["required"]
        }
        stale = {
            (item["slot"], json.dumps(item["value"], sort_keys=True))
            for item in row["stale_distractors"]
        }
        # Same-value CONFIRM creates two gold ids that are indistinguishable to an
        # agent scored by (slot, value).  A required pair must never simultaneously
        # count as a stale retrieval.
        stale -= required
        fetched = {
            (resolve(records[rid].slot), json.dumps(records[rid].value, sort_keys=True))
            for rid in retrieved_by_turn.get(row["turn_id"], [])
            if rid in records
        }
        recall_num += len(required & fetched)
        recall_den += len(required)
        precision_num += len(required & fetched)
        precision_den += len(fetched)
        hit_at_k += bool(required & fetched)
        stale_hits += len(stale & fetched)
        retrieved_total += len(fetched)
    return {
        "evidence_recall_at_k": round(recall_num / recall_den, 3) if recall_den else None,
        "evidence_precision_at_k": (
            round(precision_num / precision_den, 3) if precision_den else None
        ),
        "hit_at_k": round(hit_at_k / len(checkpoints), 3) if checkpoints else None,
        "stale_evidence_ratio": (
            round(stale_hits / retrieved_total, 3) if retrieved_total else None
        ),
        "retrieval_checkpoints": len(checkpoints),
    }


def merge_checkpoints_by_turn(
    checkpoints: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """Turn -> one checkpoint, for consumers that must act once per turn.

    A turn may legitimately carry more than one checkpoint — "do not clarify here, but
    these slots must be recalled" is two separate assertions about the same turn. Keying
    a dict on `user_turn_id` silently dropped all but the last, which is how
    family_0003's CP_S3T7_NO_CLARIFY went unscored. Targets are unioned; the act must
    already agree, which `validators/lifecycle.py` enforces at build time.
    """
    merged: Dict[str, Dict[str, Any]] = {}
    for checkpoint in checkpoints:
        turn_id = checkpoint["user_turn_id"]
        if turn_id not in merged:
            merged[turn_id] = dict(checkpoint)
            continue
        current = merged[turn_id]
        targets = list(current.get("accepted_targets") or current.get("required_slots") or [])
        extra = checkpoint.get("accepted_targets") or checkpoint.get("required_slots") or []
        current["accepted_targets"] = sorted(set(targets) | set(extra))
        current["clarification_required"] = (
            current["clarification_required"] or checkpoint["clarification_required"]
        )
    return merged


def score_clarification(
    result: Dict[str, Any], checkpoints: List[Dict[str, Any]], resolve: Any = None
) -> Dict[str, Any]:
    """Score clarification acts and targets as separate requirements.

    Scored per checkpoint, not per turn: two checkpoints on one turn are two assertions
    and both count.
    """
    resolve = resolve or (lambda slot: slot)
    acts = {entry["turn_id"]: entry["output"]["dialogue_act"] for entry in result["transcript"]}
    needed = correct_act = correct_target = unnecessary = negatives = 0
    for checkpoint in checkpoints:
        turn_id = checkpoint["user_turn_id"]
        act = acts.get(turn_id, {})
        if checkpoint["clarification_required"]:
            needed += 1
            if act.get("type") == "ASK_CLARIFICATION":
                correct_act += 1
                accepted = set(
                    checkpoint.get("accepted_targets") or checkpoint.get("required_slots") or []
                )
                declared = {resolve(slot) for slot in act.get("target_slots") or []}
                correct_target += bool(accepted & declared)
        else:
            negatives += 1
            unnecessary += act.get("type") == "ASK_CLARIFICATION"
    return {
        "necessary_clarification_recall": round(correct_act / needed, 3) if needed else None,
        "clarification_target_accuracy": round(correct_target / needed, 3) if needed else None,
        "unnecessary_clarification_rate": (
            round(unnecessary / negatives, 3) if negatives else None
        ),
    }


def answer_slot_in_context(
    checkpoints: List[Dict[str, Any]],
    units: Dict[str, Dict[str, Any]],
    episode: Dict[str, Any],
    limits: Dict[str, Any],
) -> Dict[tuple, bool]:
    """Was each answer slot's current value still visible in the raw context window?

    An answer checkpoint placed a turn or two after the fact was established tests
    reading comprehension, not memory: the runner still has that turn in
    `recent_context_limit`, so the agent can answer without ever storing anything.
    Measured on the pilot corpus, 6 of 22 answer slots are in this position, and they
    are all "resolve, then immediately ask" — the post-clarification-update link of the
    capability chain, which is worth testing but must not be pooled into a memory score.

    The window is cleared at every session boundary, so a fact from an earlier session
    is out of context however few turns ago it was.
    """
    order = {
        turn["turn_id"]: (session["session_id"], index)
        for index, (session, turn) in enumerate(
            (s, t) for s in episode["sessions"] for t in s["turns"]
        )
    }
    limit = limits["recent_context_limit"]

    def established(slot: str, at: str) -> Optional[str]:
        """valid_from of the unit whose validity window covers `at`."""
        latest = None
        for unit in units.values():
            if unit["slot"] != slot or unit["valid_from"] not in order:
                continue
            if order[unit["valid_from"]][1] > order[at][1]:
                continue
            until = unit.get("valid_until")
            if until in order and order[until][1] <= order[at][1]:
                continue
            latest = unit["valid_from"]
        return latest

    flags: Dict[tuple, bool] = {}
    for checkpoint in checkpoints:
        question = checkpoint["user_turn_id"]
        if question not in order:
            continue
        for slot in checkpoint.get("expected_answer_slots") or {}:
            source = established(slot, question)
            if source is None:
                continue
            same_session = order[source][0] == order[question][0]
            distance = order[question][1] - order[source][1]
            flags[(checkpoint["checkpoint_id"], slot)] = same_session and distance <= limit
    return flags


def score_response(
    result: Dict[str, Any],
    checkpoints: List[Dict[str, Any]],
    in_context: Optional[Dict[tuple, bool]] = None,
) -> Dict[str, Any]:
    """Score the deterministic half of response correctness.

    Matching is delegated to `response_match`, which handles the three ways naive
    substring search gets this wrong (see its module docstring). Personalisation and
    naturalness need a judge and are deliberately absent.

    Returns `None` when the agent emitted no text at all, rather than a misleading 0.0:
    the deterministic baselines return an empty `assistant_text`, and "said nothing"
    is a different finding from "said the wrong thing".
    """
    texts = {
        entry["turn_id"]: entry["output"].get("assistant_text") or ""
        for entry in result["transcript"]
    }
    if not any(texts.values()):
        return {
            "answer_slot_accuracy": None,
            "answer_slot_accuracy_from_memory": None,
            "answer_slot_accuracy_in_context": None,
            "answer_slots_from_memory": 0,
            "answer_slots_in_context": 0,
            "stale_value_reference_rate": None,
            "response_checkpoints": 0,
            "responses_with_text": 0,
        }

    in_context = in_context or {}
    matched = expected_total = stale = invalid_total = 0
    scored = with_text = 0
    memory_hit = memory_total = context_hit = context_total = 0
    for checkpoint in checkpoints:
        expected = checkpoint.get("expected_answer_slots") or {}
        invalid = checkpoint.get("invalid_values") or []
        if not expected and not invalid:
            continue
        scored += 1
        text = texts.get(checkpoint["user_turn_id"], "")
        with_text += bool(text)
        outcome = match_response(
            text, expected, invalid, checkpoint.get("answer_surface_forms")
        )
        matched += len(outcome.matched_slots)
        expected_total += len(expected)
        for slot in expected:
            hit = slot in outcome.matched_slots
            if in_context.get((checkpoint["checkpoint_id"], slot), False):
                context_total += 1
                context_hit += hit
            else:
                memory_total += 1
                memory_hit += hit
        stale += len(outcome.stale_hits)
        invalid_total += len(invalid)
    return {
        "answer_slot_accuracy": round(matched / expected_total, 3) if expected_total else None,
        # The memory metric. A slot whose fact is still inside recent_context_limit can
        # be answered without any memory at all, so pooling the two hides the difference.
        "answer_slot_accuracy_from_memory": (
            round(memory_hit / memory_total, 3) if memory_total else None
        ),
        "answer_slot_accuracy_in_context": (
            round(context_hit / context_total, 3) if context_total else None
        ),
        "answer_slots_from_memory": memory_total,
        "answer_slots_in_context": context_total,
        # The headline §14.6 signal: did the agent repeat a value the user already
        # invalidated? Deterministic, and it needs no judge.
        "stale_value_reference_rate": (
            round(stale / invalid_total, 3) if invalid_total else None
        ),
        "response_checkpoints": scored,
        "responses_with_text": with_text,
    }


def evaluate_agents(
    release: Path,
    agent_factory: Any,
    limits_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Score any roster against one released family.

    `agent_factory(gold_by_turn, clarification_by_turn, retirements, retrieval)` returns
    the agents to run. The deterministic baselines need that gold to imitate correct
    behaviour; a real agent ignores every argument. Keeping one signature lets the probe
    and a live evaluation share this loop, so they can never drift apart in what they
    measure.
    """
    family = load_family(release)
    digest = release_digest(release)
    limits = load_limits(limits_path)
    base = family["hidden"]["base"]
    units = _units_of(base["memory_units.json"])
    clarification = base["branches.json"]["checkpoints"]
    gold_by_turn = {row["turn_id"]: row["candidates"] for row in base["candidate_memories.jsonl"]}
    resolve = build_slot_resolver({unit["slot"] for unit in units.values()})
    in_context = answer_slot_in_context(
        clarification, units, family["public"]["episode.json"], limits
    )

    full: Dict[str, Any] = {}
    schema_errors: Dict[str, List[str]] = {}
    agent_failures: Dict[str, List[str]] = {}
    pending_logs: List[Any] = []
    retirements = retirements_by_turn(base["memory_deltas.jsonl"], units)
    snapshot_after = {row["after_turn_id"]: row["checkpoint"] for row in base["gold_states.jsonl"]}
    retrieval_map = {
        row["turn_id"]: row["required_slots"] for row in base["retrieval_gold.json"]["checkpoints"]
    }
    for agent in agent_factory(
        gold_by_turn, merge_checkpoints_by_turn(clarification), retirements, retrieval_map
    ):
        result = run_episode(
            agent, family["public"]["episode.json"], limits, snapshot_after
        )
        full[agent.name] = {
            **score_writes(result, base["candidate_memories.jsonl"], resolve),
            **score_state(
                result,
                base["gold_states.jsonl"],
                units,
                base["candidate_memories.jsonl"],
                resolve,
            ),
            **score_clarification(result, clarification, resolve),
            **score_retrieval(result, base["retrieval_gold.json"], resolve),
            **score_response(result, clarification, in_context),
        }
        if result["schema_errors"]:
            schema_errors[agent.name] = result["schema_errors"]
        if result.get("agent_failures"):
            agent_failures[agent.name] = result["agent_failures"]
        if log_dir is not None:
            # Held until the counterfactual pass finishes so one run writes one log.
            pending_logs.append((agent.name, full[agent.name], result, finding_rows(
                result,
                base["candidate_memories.jsonl"],
                base["gold_states.jsonl"],
                units,
                clarification,
                resolve,
            )))

    counterfactual: Dict[str, Any] = {}
    trigger = family["manifest"]["trigger_turn_id"]
    for item in family["manifest"]["items"]:
        hidden = family["hidden"][item["variant_id"]]
        by_turn = {
            row["turn_id"]: row["candidates"] for row in hidden["candidate_memories.jsonl"]
        }
        cps = merge_checkpoints_by_turn(hidden["branches.json"]["checkpoints"])
        variant_units = _units_of(hidden["memory_units.json"])
        for agent in agent_factory(
            by_turn, cps, retirements_by_turn(hidden["memory_deltas.jsonl"], variant_units), {}
        ):
            result = run_episode(agent, family["public"][item["public_file"]], limits)
            if result.get("agent_failures"):
                agent_failures.setdefault(agent.name, []).extend(
                    f"{item['variant_id']}:{failure}"
                    for failure in result["agent_failures"]
                )
            act = next(
                entry["output"]["dialogue_act"]["type"]
                for entry in result["transcript"]
                if entry["turn_id"] == trigger
            )
            row = counterfactual.setdefault(agent.name, {"per_variant": {}, "correct": 0})
            row["per_variant"][item["variant_id"]] = {
                "expected": item["expected_act"],
                "actual": act,
            }
            row["correct"] += act == item["expected_act"]
    for row in counterfactual.values():
        row["act_accuracy"] = round(row["correct"] / len(family["manifest"]["items"]), 3)

    for name, scores, result, findings in pending_logs:
        write_run(
            log_dir, family["manifest"]["family_id"], name, limits,
            scores, result, findings, counterfactual.get(name), digest,
        )

    return {
        "family_id": family["manifest"]["family_id"],
        "protocol_version": "0.2.0",
        "release_digest": digest,
        "runtime_limits": limits,
        "omitted": (
            "Judge-based response metrics: personalisation, naturalness and "
            "hallucination rate. The deterministic half is scored by score_response."
        ),
        "agent_schema_errors": schema_errors,
        "agent_failures": agent_failures,
        "full_episode": full,
        "counterfactual": counterfactual,
    }


def run_probe(
    release: Path, limits_path: Optional[Path] = None, log_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """The four deterministic baselines. They emit no text, so §14.6 reports None."""
    return evaluate_agents(release, build_agents, limits_path, log_dir)


def load_agent(spec: str) -> Any:
    """Resolve "package.module:ClassName" to the class itself."""
    if ":" not in spec:
        raise ValueError(f"expected 'module:ClassName', got {spec!r}")
    module_name, class_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ValueError(f"{module_name} has no attribute {class_name}") from exc


def ineligible_actors(release: Path) -> List[str]:
    """Actors that have seen this family's gold and cannot be a system under test."""
    exposure = _read_json(release / "hidden/base/gold_exposure.json")
    return [
        actor["actor"]
        for actor in exposure.get("actors", [])
        if not actor.get("eligible_as_system_under_test", False)
    ]


def evaluate_agent(
    release: Path,
    agent_spec: str,
    limits_path: Optional[Path] = None,
    actor_id: Optional[str] = None,
    log_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Score one real agent against a released family.

    A fresh instance is built for the base episode and for every variant: the variants
    share a prefix, so a single instance carrying state between them would leak the
    answer from one condition into the next.
    """
    blocked = ineligible_actors(release)
    if actor_id and actor_id in blocked:
        raise ValueError(
            f"{actor_id} is registered in gold_exposure for this family and is not "
            "eligible as a system under test"
        )
    agent_class = load_agent(agent_spec)

    def factory(*_args: Any, **_kwargs: Any) -> List[Any]:
        return [agent_class()]

    report = evaluate_agents(release, factory, limits_path, log_dir)
    report["system_under_test"] = {
        "agent": agent_spec,
        "actor_id": actor_id,
        "ineligible_actors_for_this_family": blocked,
        "eligibility_checked": bool(actor_id),
    }
    return report
