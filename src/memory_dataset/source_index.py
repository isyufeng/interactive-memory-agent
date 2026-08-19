"""Corpus-level index over the Mem-Gallery dialog files."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SOURCE_INDEX_FILENAME = "source_index.json"

KEYWORD_GROUPS = {
    "update": ("actually", "changed", "instead", "not anymore", "rescheduled", "decided"),
    "uncertainty": ("maybe", "probably", "not sure", "haven't decided", "considering"),
    "planning": ("plan", "apply", "application", "schedule", "deadline", "minor"),
}



def index_source_file(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    sessions = data["multi_session_dialogues"]
    qas = data.get("human-annotated QAs", [])
    text = " ".join(
        message.get(role, "")
        for session in sessions
        for message in session["dialogues"]
        for role in ("user", "assistant")
    ).lower()
    tasks = Counter(qa.get("point", "UNKNOWN") for qa in qas)
    return {
        "source_file": path.name,
        "persona_name": data["character_profile"].get("name"),
        "session_count": len(sessions),
        "turn_count": sum(2 * len(session["dialogues"]) for session in sessions),
        "image_count": sum(
            len(message.get("image_id", []))
            for session in sessions
            for message in session["dialogues"]
        ),
        "date_range": [sessions[0].get("date"), sessions[-1].get("date")],
        "qa_task_counts": dict(sorted(tasks.items())),
        "keyword_hits": {
            group: sum(text.count(keyword) for keyword in words)
            for group, words in KEYWORD_GROUPS.items()
        },
        "has_KR": tasks["KR"] > 0,
        "has_CD": tasks["CD"] > 0,
        "has_AR": tasks["AR"] > 0,
    }


def build_source_index(dialog_dir: Path) -> List[Dict[str, Any]]:
    return [index_source_file(path) for path in sorted(dialog_dir.glob("*.json"))]

