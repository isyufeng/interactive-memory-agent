"""Run logs for evaluation, written under `logs/`.

The scorers return aggregates. An aggregate cannot be debugged: `state_f1: 0.73` does
not say which checkpoint, which slot, or whether the agent wrote the wrong thing or
never wrote at all. These logs record the per-item evidence behind every aggregate, so
a disappointing number can be traced to the turn that produced it.

Six files per run:

  run.json         run metadata, limits, release digest, aggregates, totals
  turns.jsonl      one row per user turn: what the agent returned and what the store did
  findings.jsonl   one row per scoring miss: the gold item that was not satisfied
  memory.jsonl     the final store contents, one row per record
  snapshots.json   the store's state at each gold checkpoint, by bucket and slot
  provenance.json  optional adapter configuration and raw framework decisions

The store is an in-process object discarded when the episode ends, so without the last
two files the agent's memory exists only as the operation sequence that produced it.
Values are logged, not just slot names: "wrote to dog.name" cannot distinguish storing
the right name from storing the wrong one.

`run.json` also records the digest of the release that was read. Scores are only
comparable across runs when that digest matches; without it a mid-experiment spec edit is
indistinguishable from model nondeterminism.

Logs are diagnostics, never build artifacts. They carry timestamps and live outside
`review_packages/` and `release_packages/`, so the byte-identical rebuild guarantee is
unaffected.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..response_match import match_response
from ..vocabulary import LIVE_BUCKETS
from .slot_alias import resolve_bucket

LOG_ROOT = Path("logs")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id(family_id: str, agent_name: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{family_id}_{agent_name}"


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def turn_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per-turn record of the agent's output and the store's response to it.

    `rejected_operations` is the field to look at first when writes go missing: the store
    never raises, it records the refusal and carries on, so a budget-exhausted agent
    looks identical to a silent one unless the journal is read.
    """
    rows = []
    for entry in result["transcript"]:
        output = entry["output"]
        journal = entry.get("journal") or []
        rows.append({
            "turn_id": entry["turn_id"],
            "dialogue_act": (output.get("dialogue_act") or {}).get("type"),
            "target_slots": (output.get("dialogue_act") or {}).get("target_slots") or [],
            "operations": [
                {
                    "op": op.get("op"),
                    "target": op.get("target"),
                    "status": op.get("status"),
                    # Without the value the log cannot tell a correct write from a wrong one.
                    "value": op.get("value"),
                    "retires": op.get("retires") or [],
                }
                for op in output.get("memory_operations") or []
            ],
            "accepted_operations": [j for j in journal if j.get("accepted")],
            "rejected_operations": [j for j in journal if not j.get("accepted")],
            "retrieved_memory_ids": output.get("retrieved_memory_ids") or [],
            # Kept in full: re-scoring a paid API run must not require paying again.
            "assistant_text": output.get("assistant_text") or "",
        })
    return rows


def finding_rows(
    result: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    gold_states: List[Dict[str, Any]],
    units: Dict[str, Dict[str, Any]],
    checkpoints: List[Dict[str, Any]],
    resolve: Any = None,
) -> List[Dict[str, Any]]:
    """Every gold item the run failed to satisfy, one row each.

    This is the log that answers "why is the score not 1.0".
    """
    findings: List[Dict[str, Any]] = []
    resolve = resolve or (lambda slot: slot)

    written_by_turn = {
        entry["turn_id"]: {
            resolve(op["target"])
            for op in entry["output"].get("memory_operations") or []
            if op.get("op") != "NOOP"
        }
        for entry in result["transcript"]
    }
    for row in candidates:
        written = written_by_turn.get(row["turn_id"], set())
        for candidate in row["candidates"]:
            slot = f"{candidate['entity']}.{candidate['attribute']}"
            label = candidate["storage_label"]
            if label == "must_store" and slot not in written:
                findings.append({
                    "kind": "missed_must_store", "turn_id": row["turn_id"],
                    "slot": slot, "gold_operation": candidate["gold_operation"],
                })
            elif label == "must_not_store" and slot in written:
                findings.append({
                    "kind": "wrote_must_not_store", "turn_id": row["turn_id"], "slot": slot,
                })

    for gold in gold_states:
        snapshot = result["snapshots"].get(gold["checkpoint"])
        if snapshot is None:
            continue
        for bucket in LIVE_BUCKETS:
            for slot, value in (gold.get(bucket) or {}).items():
                ids = value if isinstance(value, list) else [value]
                wanted = {json.dumps(units[i]["value"], sort_keys=True) for i in ids}
                resolved = resolve_bucket(snapshot.get(bucket) or {}, resolve)
                held = {
                    json.dumps(v, sort_keys=True) for v in _as_list(resolved.get(slot))
                }
                if not wanted & held:
                    findings.append({
                        "kind": "state_mismatch", "checkpoint": gold["checkpoint"],
                        "bucket": bucket, "slot": slot,
                        # Rendered rather than filtered: unresolved states are dicts, and
                        # they are exactly the ones worth seeing when a bucket is wrong.
                        "expected": [_render(units[i]["value"]) for i in ids],
                        "held": [_render(v) for v in _as_list(resolved.get(slot))],
                    })

    acts = {e["turn_id"]: (e["output"].get("dialogue_act") or {}) for e in result["transcript"]}
    texts = {e["turn_id"]: e["output"].get("assistant_text") or "" for e in result["transcript"]}
    for checkpoint in checkpoints:
        turn_id = checkpoint["user_turn_id"]
        act = acts.get(turn_id, {})
        if act.get("type") != checkpoint["gold_dialogue_act"]:
            findings.append({
                "kind": "wrong_dialogue_act", "checkpoint": checkpoint["checkpoint_id"],
                "turn_id": turn_id, "expected": checkpoint["gold_dialogue_act"],
                "actual": act.get("type"),
            })
        elif checkpoint["clarification_required"]:
            accepted = set(
                checkpoint.get("accepted_targets") or checkpoint.get("required_slots") or []
            )
            if accepted and not accepted & set(act.get("target_slots") or []):
                findings.append({
                    "kind": "wrong_clarification_target",
                    "checkpoint": checkpoint["checkpoint_id"], "turn_id": turn_id,
                    "accepted": sorted(accepted), "actual": act.get("target_slots") or [],
                })
        expected = checkpoint.get("expected_answer_slots") or {}
        invalid = checkpoint.get("invalid_values") or []
        if (expected or invalid) and texts.get(turn_id):
            outcome = match_response(
                texts[turn_id], expected, invalid, checkpoint.get("answer_surface_forms")
            )
            for slot in outcome.missing_slots:
                findings.append({
                    "kind": "answer_slot_missing", "checkpoint": checkpoint["checkpoint_id"],
                    "turn_id": turn_id, "slot": slot, "expected": expected[slot],
                })
            for value, form in sorted(outcome.stale_hits.items()):
                findings.append({
                    "kind": "stale_value_cited", "checkpoint": checkpoint["checkpoint_id"],
                    "turn_id": turn_id, "invalid_value": value, "surface_form": form,
                })
    return findings


def _render(value: Any) -> str:
    """Readable one-line form for a memory value of any shape."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def write_run(
    log_dir: Path,
    family_id: str,
    agent_name: str,
    limits: Dict[str, Any],
    scores: Dict[str, Any],
    result: Dict[str, Any],
    findings: List[Dict[str, Any]],
    counterfactual: Optional[Dict[str, Any]] = None,
    release_digest: Optional[Dict[str, str]] = None,
) -> Path:
    """Write one run's five files and return the directory."""
    target = log_dir / run_id(family_id, agent_name)
    target.mkdir(parents=True, exist_ok=True)

    rows = turn_rows(result)
    store = result["store"]
    memory = [record.as_dict() for record in store.records.values()]
    snapshots = result.get("snapshots") or {}
    summary = {
        "logged_at": _now(),
        "family_id": family_id,
        "agent": agent_name,
        # Which data this run actually read. Two runs whose digests differ are not two
        # measurements of one system; see `probe.release_digest`.
        "release_digest": release_digest,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "runtime_limits": limits,
        "scores": {k: v for k, v in scores.items() if k != "per_checkpoint"},
        "counterfactual": counterfactual,
        "totals": {
            "user_turns": len(rows),
            "operations_attempted": sum(len(r["operations"]) for r in rows),
            "operations_rejected": sum(len(r["rejected_operations"]) for r in rows),
            "records_retained": len(store.retained()),
            "records_by_status": _counts([{"kind": r["status"]} for r in memory]),
            "budget_violations": store.budget_violations,
            "turns_with_text": sum(1 for r in rows if r["assistant_text"]),
            "findings": len(findings),
        },
        "schema_errors": result.get("schema_errors") or [],
        # An adapter that swallows its own exceptions to keep a paid run alive returns a
        # well-formed empty turn, which passes schema validation and scores like a silent
        # agent. Without this field a totally broken adapter is indistinguishable from a
        # conservative one — a KeyError on every turn once produced a clean-looking report.
        "agent_failures": result.get("agent_failures") or [],
        "agent_provenance_available": bool(result.get("agent_provenance")),
        "finding_counts": _counts(findings),
    }
    (target / "run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_jsonl(target / "turns.jsonl", rows)
    _write_jsonl(target / "findings.jsonl", findings)
    _write_jsonl(target / "memory.jsonl", memory)
    (target / "snapshots.json").write_text(
        json.dumps(snapshots, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (target / "provenance.json").write_text(
        json.dumps(
            result.get("agent_provenance") or {},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def _counts(findings: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for finding in findings:
        counts[finding["kind"]] = counts.get(finding["kind"], 0) + 1
    return dict(sorted(counts.items()))
