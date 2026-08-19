"""Dialogue generation providers: authored drafts today, API/local models later."""

import json
from pathlib import Path
from typing import Any, Dict, Protocol


class SessionGenerator(Protocol):
    """Provider boundary for authored, API-backed, or local-model generation."""

    def generate(
        self,
        spec: Dict[str, Any],
        scenario: Dict[str, Any],
        graph: Dict[str, Any],
        plan: Dict[str, Any],
        spec_dir: Path,
    ) -> Dict[str, Any]:
        ...


class AuthoredDraftGenerator:
    """Load a reviewed draft stored as episode data rather than Python code."""

    def generate(self, spec, scenario, graph, plan, spec_dir):
        draft = spec["dialogue_generation"].get("draft_file")
        if not draft:
            raise ValueError("authored_draft mode requires dialogue_generation.draft_file")
        return json.loads((spec_dir / draft).read_text(encoding="utf-8"))


GENERATORS: Dict[str, SessionGenerator] = {
    "authored_draft": AuthoredDraftGenerator(),
}
