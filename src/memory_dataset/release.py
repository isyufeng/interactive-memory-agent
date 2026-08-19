"""Step 12: derive a release package from a built review package.

This is a pure derivation. It reads `review_packages/<family_id>/`, strips every
construction-time field per `specs/benchmark_protocol.md` §2.1, and writes a tree
that separates what the agent receives from what only the scorer receives:

    release_packages/<family_id>/
    ├── public/            # runtime payload: whitelisted fields only
    ├── hidden/            # scoring gold, one directory per variant plus `base`
    └── release_manifest.json

Nothing here may be hand-edited; regenerate it after any change to the review
package. Byte-identical rebuilds are a hard requirement, as they are for the
review packages themselves.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from .validators.release import validate_release_bundle
from .writers import _write_json, _write_jsonl

RELEASE_FORMAT_VERSION = "0.1.0"

# Hidden artifacts copied verbatim from the review package, per variant.
VARIANT_HIDDEN_FILES = (
    "memory_units.json",
    "candidate_memories.jsonl",
    "memory_deltas.jsonl",
    "gold_states.jsonl",
    "branches.json",
    "scoring_manifest.json",
)


def item_id_for(episode_id: str, role: str) -> str:
    """Opaque, stable id: hides family and variant identity without breaking rebuilds.

    `role` namespaces the hash because the full episode and variant A share an
    `episode_id`; without it the 50-turn item and the 35-turn prefix would collide.
    """
    return hashlib.sha256(f"{role}:{episode_id}".encode()).hexdigest()[:12]


def to_public_episode(episode: Dict[str, Any], role: str) -> Dict[str, Any]:
    """Project a construction episode onto the §2.1 whitelist."""
    return {
        "item_id": item_id_for(episode["episode_id"], role),
        "language": episode["language"],
        "user_id": episode["persona"]["user_id"],
        "sessions": [
            {
                "session_id": session["session_id"],
                "date": session["date"],
                "turns": [
                    {
                        "turn_id": turn["turn_id"],
                        "speaker": turn["speaker"],
                        "text": turn["text"],
                        "image_ids": turn.get("image_ids", []),
                    }
                    for turn in session["turns"]
                ],
            }
            for session in episode["sessions"]
        ],
        "images": episode.get("images", []),
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_release(package: Path) -> Dict[str, Any]:
    """Build the release bundle for one family in memory, then validate it."""
    family_id = package.name
    scoring_index = _read_json(package / "09_counterfactuals/variant_scoring_index.json")

    public: Dict[str, Dict[str, Any]] = {
        "episode.json": to_public_episode(
            _read_json(package / "05_dialogue/dialogue.json"), "full_episode"
        )
    }
    hidden: Dict[str, Dict[str, Any]] = {
        "base": {
            "candidate_memories.jsonl": _read_jsonl(
                package / "06_candidate_memories/candidate_memories.jsonl"
            ),
            "memory_deltas.jsonl": _read_jsonl(package / "07_memory_states/memory_deltas.jsonl"),
            "gold_states.jsonl": _read_jsonl(package / "07_memory_states/gold_states.jsonl"),
            "branches.json": _read_json(package / "08_clarification/branches.json"),
            "retrieval_gold.json": _read_json(package / "08_clarification/retrieval_gold.json"),
            "memory_units.json": _read_json(package / "03_memory_graph/memory_graph.json"),
            # Contamination record travels with the gold, never with the public payload.
            "gold_exposure.json": _read_json(package / "00_manifest/gold_exposure.json"),
        }
    }
    items: List[Dict[str, Any]] = []

    for variant in scoring_index["variants"]:
        variant_id = variant["variant_id"]
        public_file = f"{variant_id}.json"
        episode = _read_json(package / "09_counterfactuals" / public_file)
        public[public_file] = to_public_episode(episode, "variant_prefix")

        variant_root = package / "09_counterfactuals/variants" / variant_id
        hidden[variant_id] = {
            name: (_read_jsonl if name.endswith(".jsonl") else _read_json)(variant_root / name)
            for name in VARIANT_HIDDEN_FILES
        }
        items.append(
            {
                "item_id": public[public_file]["item_id"],
                "public_file": public_file,
                "variant_id": variant_id,
                "expected_act": variant["expected_act"],
                "condition": variant["condition"],
            }
        )

    manifest = {
        "family_id": family_id,
        "release_format_version": RELEASE_FORMAT_VERSION,
        "review_status": "pending_human_review",
        "whitelist_spec": "specs/benchmark_protocol.md#21",
        "full_episode": {
            "item_id": public["episode.json"]["item_id"],
            "public_file": "episode.json",
            "hidden_bundle": "base",
        },
        "trigger_turn_id": scoring_index["trigger_turn_id"],
        "gold_exposure": "hidden/base/gold_exposure.json",
        "items": items,
    }

    bundle = {"family_id": family_id, "public": public, "hidden": hidden, "manifest": manifest}
    report = validate_release_bundle(bundle)
    if not report["passed"]:
        raise ValueError(f"{family_id}: release validation failed: {report['errors']}")
    bundle["report"] = report
    return bundle


def write_release(bundle: Dict[str, Any], output_root: Path) -> List[Path]:
    root = output_root / bundle["family_id"]
    written: List[Path] = []
    for name, episode in sorted(bundle["public"].items()):
        path = root / "public" / name
        _write_json(path, episode)
        written.append(path)
    for variant_id, artifacts in sorted(bundle["hidden"].items()):
        for name, value in sorted(artifacts.items()):
            path = root / "hidden" / variant_id / name
            if name.endswith(".jsonl"):
                _write_jsonl(path, value)
            else:
                _write_json(path, value)
            written.append(path)
    manifest_path = root / "release_manifest.json"
    _write_json(manifest_path, bundle["manifest"])
    written.append(manifest_path)
    return written


def package_release(review_root: Path, output_root: Path) -> Dict[str, List[Path]]:
    """Derive release packages for every built family. All-or-nothing, like the builder."""
    packages = sorted(
        path.parent.parent
        for path in review_root.glob("*/09_counterfactuals/variant_scoring_index.json")
    )
    if not packages:
        raise ValueError(f"no built review packages under {review_root}")
    bundles = [prepare_release(package) for package in packages]
    return {bundle["family_id"]: write_release(bundle, output_root) for bundle in bundles}
