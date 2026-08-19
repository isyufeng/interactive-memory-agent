"""Normalize selected source sessions without inferring any memory state."""

from collections.abc import Iterable
from typing import Any, Dict


def normalize_seed(
    data: Dict[str, Any], seed_id: str, selected_session_ids: Iterable[str]
) -> Dict[str, Any]:
    """Normalize arbitrary selected source sessions without lifecycle inference."""
    selected = set(selected_session_ids)
    source_sessions = [
        session for session in data["multi_session_dialogues"] if session["session_id"] in selected
    ]
    found = {session["session_id"] for session in source_sessions}
    if found != selected:
        raise ValueError(f"selected source sessions missing: {sorted(selected - found)}")
    sessions = []
    source_images = []
    for internal_id, source in enumerate(source_sessions, start=1):
        turns = []
        number = 1
        for dialogue in source["dialogues"]:
            images = dialogue.get("image_id", [])
            source_images.extend(images)
            for speaker in ("user", "assistant"):
                turns.append(
                    {
                        "turn_id": f"S{internal_id}T{number}",
                        "speaker": speaker,
                        "text": dialogue[speaker],
                        "image_ids": images if speaker == "user" else [],
                        "source_turn_ref": dialogue["round"],
                    }
                )
                number += 1
        sessions.append(
            {
                "session_id": internal_id,
                "date": source.get("date"),
                "source_session_ref": source["session_id"],
                "turns": turns,
            }
        )
    relevant_qas = [
        qa
        for qa in data.get("human-annotated QAs", [])
        if any(clue.split(":", 1)[0] in selected for clue in qa.get("clue", []))
    ]
    return {
        "seed_id": seed_id,
        "persona": data["character_profile"],
        "sessions": sessions,
        "source_qa": relevant_qas,
        "source_evidence": sorted({clue for qa in relevant_qas for clue in qa.get("clue", [])}),
        "source_images": list(dict.fromkeys(source_images)),
    }

