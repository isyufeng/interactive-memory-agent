"""Render an annotated, human-readable transcript of a built review package.

Joins the dialogue with the session plan, the memory graph, the step-6 candidate
labels, the step-7 deltas and gold states, and the step-8 branches, so that a
reviewer can check must-include coverage, must-not-include leakage, and lifecycle
expression in one linear read instead of paging between artifacts.

    python scripts/render_transcript.py review_packages/family_0001
    python scripts/render_transcript.py review_packages/family_0001 -o TRANSCRIPT.md

Read-only: it never writes into the review package.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import yaml

LABELS = {"must_store": "MS", "optional_store": "OS", "must_not_store": "MNS"}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return repr(value) if isinstance(value, str) else str(value)


def _slot_map(bucket: Dict[str, Any]) -> str:
    if not bucket:
        return "-"
    return "; ".join(f"{slot}={_fmt(value)}" for slot, value in sorted(bucket.items()))


def collect_turn_notes(pkg: Path) -> Dict[str, List[str]]:
    """Everything the annotations say about a turn, keyed by turn id."""
    notes: Dict[str, List[str]] = defaultdict(list)

    graph = _read_json(pkg / "03_memory_graph/memory_graph.json")
    for unit in graph["memory_units"]:
        mid, slot = unit["memory_id"], unit["slot"]
        notes[unit["valid_from"]].append(
            f"graph OPEN  {mid} [{unit['status']}] {slot} = {_fmt(unit['value'])}"
        )
        if unit.get("valid_until"):
            notes[unit["valid_until"]].append(f"graph CLOSE {mid} {slot} (no longer current)")
    for turn_id in graph.get("must_not_store_turns", []):
        notes[turn_id].append("graph: declared in must_not_store_turns")

    for row in _read_jsonl(pkg / "06_candidate_memories/candidate_memories.jsonl"):
        for cand in row["candidates"]:
            tag = LABELS.get(cand["storage_label"], cand["storage_label"])
            notes[row["turn_id"]].append(
                f"step6 [{tag}] {cand['gold_operation']} "
                f"{cand['entity']}.{cand['attribute']} = {_fmt(cand['value'])} "
                f"({cand['lifecycle']}, {cand.get('memory_id', 'no memory_id')}) "
                f"— {cand['reason']}"
            )

    # Delta checkpoints are named after_<turn_id>; anchor them on that turn.
    for row in _read_jsonl(pkg / "07_memory_states/memory_deltas.jsonl"):
        turn_id = row["checkpoint"].removeprefix("after_")
        for delta in row["gold_delta"]:
            ids = " ".join(
                f"{key}={delta[key]}"
                for key in ("old_memory_id", "old_memory_ids", "new_memory_id")
                if delta.get(key)
            )
            notes[turn_id].append(
                f"step7 delta {delta['op']} {delta.get('target', '')} {ids}".rstrip()
            )

    for row in _read_jsonl(pkg / "07_memory_states/gold_states.jsonl"):
        notes[row["after_turn_id"]].append(
            f"step7 STATE {row['checkpoint']}: "
            f"active {{{_slot_map(row['active'])}}} | "
            f"tentative {{{_slot_map(row['tentative'])}}} | "
            f"unresolved {{{_slot_map(row['unresolved'])}}} | "
            f"superseded {_fmt(row['superseded']) if row['superseded'] else '-'} | "
            f"retracted {_fmt(row['retracted']) if row.get('retracted') else '-'}"
        )

    for cp in _read_json(pkg / "08_clarification/branches.json")["checkpoints"]:
        required = "CLARIFICATION REQUIRED" if cp["clarification_required"] else "no clarification"
        slots = _fmt(cp["required_slots"]) if cp.get("required_slots") else "-"
        reason = cp.get("reason") or cp.get("reason_code", "")
        notes[cp["user_turn_id"]].append(
            f"step8 {cp['checkpoint_id']}: {required}, gold act {cp['gold_dialogue_act']}, "
            f"required slots {slots}" + (f" — {reason}" if reason else "")
        )
    return notes


def render(pkg: Path) -> str:
    dialogue = _read_json(pkg / "05_dialogue/dialogue.json")
    plan = yaml.safe_load((pkg / "04_session_plan/session_plan.yaml").read_text(encoding="utf-8"))
    plans = {session["session_id"]: session for session in plan["sessions"]}
    notes = collect_turn_notes(pkg)
    annotated = {
        row["turn_id"] for row in _read_jsonl(pkg / "06_candidate_memories/candidate_memories.jsonl")
    }

    turn_total = sum(len(session["turns"]) for session in dialogue["sessions"])
    out: List[str] = [
        f"# Annotated transcript — {dialogue['episode_id']}",
        "",
        (
            "> Generated by `scripts/render_transcript.py`. Do not hand-edit; "
            "fix the specs under `episode_specs/` and rebuild."
        ),
        "",
        (
            f"{len(dialogue['sessions'])} sessions, {turn_total} turns. "
            "Checkboxes are for the reviewer; nothing here is machine-verified."
        ),
        "",
        "Legend: `[MS]` must_store · `[OS]` optional_store · `[MNS]` must_not_store",
    ]

    for session in dialogue["sessions"]:
        spec = plans[session["session_id"]]
        out += [
            "",
            "---",
            "",
            f"## Session {session['session_id']} — {session['date']} — {spec['purpose']}",
            "",
            f"- **turns**: {len(session['turns'])} (plan: {spec['style']['turn_count']})",
            "- **must_include** — is each one actually said?",
        ]
        out += [f"  - [ ] {item}" for item in spec["must_include"]]
        out.append("- **must_not_include** — confirm each is absent (future-fact leakage):")
        out += [f"  - [ ] absent: {item}" for item in spec["must_not_include"]]
        out += [f"- **planned operations**: {', '.join(spec['operations'])}", ""]

        for turn in session["turns"]:
            turn_id = turn["turn_id"]
            speaker = "USER" if turn["speaker"] == "user" else "ASST"
            out.append(f"**{turn_id}** {speaker} | {turn['text']}")
            out += [f"  > {note}" for note in notes.get(turn_id, [])]
            if turn["speaker"] == "user" and turn_id not in annotated:
                out.append("  > **NO STEP-6 ANNOTATION** — every user turn should carry one")
            out.append("")

    index_path = pkg / "09_counterfactuals/variant_scoring_index.json"
    if index_path.exists():
        index = _read_json(index_path)
        out += [
            "---",
            "",
            "## Counterfactual family",
            "",
            (
                f"Trigger turn `{index['trigger_turn_id']}`, base variant "
                f"`{index['base_variant_id']}`. The trigger text must be byte-identical "
                "across variants; only the declared history differs."
            ),
            "",
            "| variant | condition | expected act |",
            "|---|---|---|",
        ]
        out += [
            f"| {v['variant_id']} | {v['condition']} | {v['expected_act']} |"
            for v in index["variants"]
        ]
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="path to a built review package directory")
    parser.add_argument("-o", "--output", type=Path, help="write here instead of stdout")
    args = parser.parse_args()

    if not (args.package / "05_dialogue/dialogue.json").exists():
        parser.error(f"{args.package} does not look like a review package")

    text = render(args.package)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(text)


if __name__ == "__main__":
    main()
