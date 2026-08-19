"""Separate "wrote the wrong thing" from "wrote the right thing under a different name".

A system that stores exactly the right facts at exactly the right turns still scores zero
on every slot-keyed metric if it invents `daycare_location` where the gold says
`dog.daycare_location`. That failure and a genuine memory failure are indistinguishable in
the aggregates, so a disappointing `state_f1` cannot be interpreted without this split.

Two measurements, both from artifacts already on disk — no API calls, nothing to pay for:

**A. Slot notation loss.** Of the records the system stored, how many land on a gold slot
under strict resolution (`eval/slot_alias`, which fixes notation only), and how many more
land under a deliberately over-generous relaxation that matches on any shared dotted
segment? The relaxed number is an *upper bound* on what better slot naming could buy. If
strict and relaxed are close, naming is not the problem.

`analysis.md` §5 ran this by hand for the bare LLM and found relaxation recognised one
extra write out of 37 — which is why `slot_alias` was deliberately not loosened. This
script makes that check repeatable for any run.

**B. Write timing, with slots ignored entirely.** At each turn the gold marks
`must_store`, did the system write anything at all? This asks only "did it recognise that
this turn mattered", which is the decision Mem0 owns and the adapter cannot distort. A
system that scores well here and badly on state has a translation problem; one that scores
badly here has a memory problem.

    python scripts/slot_loss_analysis.py --release release_packages/family_0001 \\
        --logs 'logs/*_family_0001_mem0-1.0.9:*'
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_dataset.eval.slot_alias import build_slot_resolver

_SPLIT = re.compile(r"[^a-z0-9]+")


def _segments(slot: str) -> Set[str]:
    """Dotted name to its parts, e.g. `dog.daycare_location` -> {dog, daycare, location}."""
    return {part for part in _SPLIT.split(str(slot).casefold()) if part}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def analyse(release: Path, log_dir: Path) -> Dict[str, Any]:
    units = json.loads((release / "hidden/base/memory_units.json").read_text(encoding="utf-8"))
    gold_slots = {unit["slot"] for unit in units["memory_units"]}
    resolve = build_slot_resolver(gold_slots)
    # A gold slot is only reachable by relaxation if some segment of it is distinctive; the
    # relaxed rule below is intentionally the loosest defensible one, so it over-credits.
    gold_segments = {slot: _segments(slot) for slot in gold_slots}

    records = _read_jsonl(log_dir / "memory.jsonl")
    strict = relaxed = 0
    strict_slots: Set[str] = set()
    relaxed_slots: Set[str] = set()
    per_agent_slot: Dict[str, int] = {}
    unmatched: List[str] = []
    for record in records:
        slot = record["slot"]
        per_agent_slot[slot] = per_agent_slot.get(slot, 0) + 1
        target = resolve(slot)
        if target in gold_slots:
            strict += 1
            relaxed += 1
            strict_slots.add(target)
            relaxed_slots.add(target)
            continue
        mine = _segments(slot)
        hits = [gold for gold, segments in gold_segments.items() if mine & segments]
        if hits:
            relaxed += 1
            relaxed_slots.update(hits)
        else:
            unmatched.append(slot)
    # Record counts inflate: one over-broad agent slot can accumulate a dozen unrelated
    # values and each is counted as a hit on the single gold slot it loosely resembles.
    # Distinct gold slots covered cannot be inflated that way, and the widest pile-up says
    # how much of the record count is one slot used as a dumping ground.
    widest = max(per_agent_slot.values()) if per_agent_slot else 0

    candidates = _read_jsonl(release / "hidden/base/candidate_memories.jsonl")
    must_turns = {
        row["turn_id"]
        for row in candidates
        if any(c.get("storage_label") == "must_store" for c in row["candidates"])
    }
    not_turns = {
        row["turn_id"]
        for row in candidates
        if row["candidates"]
        and all(c.get("storage_label") == "must_not_store" for c in row["candidates"])
    }
    wrote_at = {
        row["turn_id"]
        for row in _read_jsonl(log_dir / "turns.jsonl")
        if any(op.get("op") != "NOOP" for op in row.get("operations") or [])
    }
    return {
        "run": log_dir.name,
        "records_stored": len(records),
        "gold_slots": len(gold_slots),
        "slot_strict_hits": strict,
        "slot_relaxed_hits": relaxed,
        "gold_slots_covered_strict": len(strict_slots),
        "gold_slots_covered_relaxed": len(relaxed_slots),
        "agent_slots_used": len(per_agent_slot),
        "widest_agent_slot": widest,
        "slot_unmatched_examples": sorted(set(unmatched))[:6],
        "must_store_turns": len(must_turns),
        "must_store_turns_written": len(must_turns & wrote_at),
        "must_not_store_turns": len(not_turns),
        "must_not_store_turns_written": len(not_turns & wrote_at),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--logs", required=True, help="Glob of run-log directories.")
    args = parser.parse_args()

    rows = [analyse(args.release, Path(d)) for d in sorted(glob.glob(args.logs)) if Path(d).is_dir()]
    if not rows:
        print("no run logs matched", file=sys.stderr)
        return 2
    total = {key: sum(row[key] for row in rows) for key in (
        "records_stored", "slot_strict_hits", "slot_relaxed_hits",
        "must_store_turns", "must_store_turns_written",
        "must_not_store_turns", "must_not_store_turns_written",
    )}
    stored = total["records_stored"] or 1
    gold_n = rows[0]["gold_slots"]
    cov_s = sum(r["gold_slots_covered_strict"] for r in rows) / len(rows)
    cov_r = sum(r["gold_slots_covered_relaxed"] for r in rows) / len(rows)
    print(f"runs: {len(rows)}   records stored: {total['records_stored']}   "
          f"gold slots: {gold_n}")
    print(f"  slot hits, strict   {total['slot_strict_hits']:4}  "
          f"({100 * total['slot_strict_hits'] / stored:.1f}% of records)")
    print(f"  slot hits, relaxed  {total['slot_relaxed_hits']:4}  "
          f"({100 * total['slot_relaxed_hits'] / stored:.1f}% of records)")
    print(f"  gold slots covered, strict  {cov_s:.1f}/{gold_n} "
          f"({100 * cov_s / gold_n:.0f}%)   relaxed {cov_r:.1f}/{gold_n} "
          f"({100 * cov_r / gold_n:.0f}%)   <- not inflatable by pile-up")
    print(f"  agent slots used per run {sum(r['agent_slots_used'] for r in rows) / len(rows):.1f}"
          f"   widest single slot holds {max(r['widest_agent_slot'] for r in rows)} records")
    must = total["must_store_turns"] or 1
    print(f"  must_store turns written at      "
          f"{total['must_store_turns_written']}/{total['must_store_turns']} "
          f"({100 * total['must_store_turns_written'] / must:.1f}%)  [slots ignored]")
    if total["must_not_store_turns"]:
        print(f"  must_not_store turns written at  "
              f"{total['must_not_store_turns_written']}/{total['must_not_store_turns']}")
    print(f"  unmatched slot examples: {rows[0]['slot_unmatched_examples']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
