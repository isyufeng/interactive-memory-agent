"""Serialization helpers and the on-disk shape of a review package."""

import hashlib
import json
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .source_index import SOURCE_INDEX_FILENAME


def load_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_yaml(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def repo_relative(path: Path) -> str:
    """Record paths relative to the project root so manifests stay machine-independent."""
    for parent in path.parents:
        if (parent / "pyproject.toml").is_file():
            return path.relative_to(parent).as_posix()
    return Path(path.parent.name, path.name).as_posix()



def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )



BUILD_MANIFEST = ".build_manifest.json"


def _carry_forward_unmanaged(staged: Path, destination: Path) -> List[str]:
    """Copy files the builder did not create into the staging directory.

    Hand-written review notes belong in review_notes/, not in a package, but a
    package is a directory a human can still drop a file into. Replacing it
    wholesale would delete that file, so anything absent from the previous build
    manifest is treated as human-authored and carried across. Files listed in the
    previous manifest but missing from this build are stale output and are
    intentionally left behind.
    """
    manifest_path = destination / BUILD_MANIFEST
    previously_generated = set()
    if manifest_path.is_file():
        previously_generated = set(json.loads(manifest_path.read_text(encoding="utf-8")))
    carried = []
    for path in sorted(destination.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(destination).as_posix()
        if relative in previously_generated or relative == BUILD_MANIFEST:
            continue
        target = staged / relative
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        carried.append(relative)
    return carried


def _swap_directory(staged: Path, destination: Path) -> None:
    """Replace a directory with a staged one using renames only.

    Writing in place leaves a half-updated package if a later stage fails, and
    never removes files that a previous build produced but this one does not.
    Swapping whole directories fixes both: the destination is either the previous
    build or the new one, and files dropped from the spec disappear with it.
    """
    if destination.is_dir():
        _carry_forward_unmanaged(staged, destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    retired = destination.with_name(destination.name + ".retired")
    if retired.exists():
        shutil.rmtree(retired)
    if destination.exists():
        os.replace(destination, retired)
    os.replace(staged, destination)
    if retired.exists():
        shutil.rmtree(retired)


def _swap_file(staged: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staged, destination)


def stage_review_package(
    staging_root: Path,
    family_id: str,
    package: Dict[str, Any],
    lifecycle: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """Write one family's review package into a staging directory.

    ``package`` carries the step 1-5 artifacts plus the shared source index;
    ``lifecycle`` carries the step 6-9 annotations, variants and their reports, and
    is omitted for specs that declare no lifecycle annotations.
    """
    output_root = staging_root
    output = output_root / family_id
    written: List[Path] = []
    files = {
        "00_manifest/source_manifest.json": (package["manifest"], "json"),
        # Contamination record: who already holds this family's answers. Travels with
        # the hidden half of the release, never with the published episode.
        "00_manifest/gold_exposure.json": (package["gold_exposure"], "json"),
        "01_seed/selection_record.json": (package["selection"], "json"),
        "01_seed/normalized_seed.json": (package["normalized"], "json"),
        "02_scenario/scenario_card.yaml": (package["scenario"], "yaml"),
        "03_memory_graph/memory_graph.json": (package["graph"], "json"),
        "04_session_plan/session_plan.yaml": (package["plan"], "yaml"),
        "05_dialogue/dialogue.json": (package["dialogue"], "json"),
        "05_dialogue/validation_report.json": (package["dialogue_report"], "json"),
    }
    for relative, (value, kind) in files.items():
        path = output / relative
        (_write_yaml if kind == "yaml" else _write_json)(path, value)
        written.append(path)
    # One corpus-wide index shared by every family, referenced from each manifest.
    index_path = output_root / SOURCE_INDEX_FILENAME
    _write_json(index_path, package["source_index"])
    written.append(index_path)
    if lifecycle is None:
        return written

    annotations = lifecycle["annotations"]
    bundles = lifecycle["bundles"]
    reports = lifecycle["reports"]
    annotation_outputs = {
        "06_candidate_memories/candidate_memories.jsonl": annotations["candidate_memory_turns"],
        "07_memory_states/memory_deltas.jsonl": annotations["memory_deltas"],
        "07_memory_states/gold_states.jsonl": annotations["gold_states"],
    }
    for relative, rows in annotation_outputs.items():
        path = output / relative
        _write_jsonl(path, rows)
        written.append(path)
    branches_path = output / "08_clarification/branches.json"
    _write_json(
        branches_path,
        {"family_id": family_id, "checkpoints": annotations["clarification_checkpoints"]},
    )
    written.append(branches_path)
    # Derived, not authored: see retrieval.py. Enables retrieval scoring.
    retrieval_path = output / "08_clarification/retrieval_gold.json"
    _write_json(retrieval_path, lifecycle["retrieval_gold"])
    written.append(retrieval_path)
    metadata_path = output / "09_counterfactuals/family_metadata.json"
    _write_json(metadata_path, annotations["counterfactual_family"])
    written.append(metadata_path)
    for variant_id, variant in lifecycle["variants"].items():
        path = output / "09_counterfactuals" / f"{variant_id}.json"
        _write_json(path, variant)
        written.append(path)
        bundle = bundles[variant_id]
        variant_root = output / "09_counterfactuals/variants" / variant_id
        # The episode itself stays at 09_counterfactuals/<id>.json: it is the public
        # prefix a solver sees, while this directory holds the hidden scoring gold.
        # Duplicating it here would also blur that separation.
        variant_files = {
            "memory_units.json": bundle["memory_units"],
            "candidate_memories.jsonl": bundle["candidate_memory_turns"],
            "memory_deltas.jsonl": bundle["memory_deltas"],
            "gold_states.jsonl": bundle["gold_states"],
            "branches.json": {
                "family_id": bundle["family_id"],
                "episode_id": bundle["episode_id"],
                "checkpoints": bundle["clarification_checkpoints"],
            },
            "scoring_manifest.json": {
                "family_id": bundle["family_id"],
                "episode_id": bundle["episode_id"],
                "variant_id": variant_id,
                "episode": f"../{variant_id}.json",
                "condition": bundle["condition"],
                "expected_act": bundle["expected_act"],
                "trigger_turn_id": bundle["trigger_turn_id"],
                "derivation_record": bundle["derivation_record"],
                "validation": reports[variant_id],
            },
        }
        for filename, value in variant_files.items():
            variant_path = variant_root / filename
            if filename.endswith(".jsonl"):
                _write_jsonl(variant_path, value)
            else:
                _write_json(variant_path, value)
            written.append(variant_path)
    scoring_index_path = output / "09_counterfactuals/variant_scoring_index.json"
    _write_json(
        scoring_index_path,
        {
            "family_id": family_id,
            "base_variant_id": annotations["counterfactual_family"]["base_variant_id"],
            "trigger_turn_id": annotations["counterfactual_family"]["trigger_turn_id"],
            "variants": [
                {
                    "variant_id": variant_id,
                    "episode_id": bundle["episode_id"],
                    "condition": bundle["condition"],
                    "expected_act": bundle["expected_act"],
                    "scoring_package": f"variants/{variant_id}",
                    "statistics": reports[variant_id]["statistics"],
                }
                for variant_id, bundle in bundles.items()
            ],
        },
    )
    written.append(scoring_index_path)
    report_path = output / "06_09_validation_report.json"
    _write_json(report_path, lifecycle["report"])
    written.append(report_path)
    position_report_path = output / "06_09_position_diversity_report.json"
    _write_json(position_report_path, lifecycle["position_audit"])
    written.append(position_report_path)
    return written


def publish_review_packages(
    output_root: Path,
    builds: Dict[str, Dict[str, Any]],
    source_index: Any,
) -> Dict[str, List[Path]]:
    """Stage every family, then swap them all into place.

    Nothing under ``output_root`` changes until each family has been written
    successfully, so a failure part-way through a batch cannot leave some families
    updated and others stale.
    """
    staging_root = output_root / ".staging"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)
    try:
        staged: Dict[str, List[Path]] = {}
        for family_id, build in builds.items():
            paths = stage_review_package(
                staging_root, family_id, build["package"], build.get("lifecycle")
            )
            # Record what this build owns, so the next one can tell its own stale
            # output apart from files a human added to the package.
            family_root = staging_root / family_id
            generated = sorted(
                path.relative_to(family_root).as_posix()
                for path in paths
                if family_root in path.parents
            )
            _write_json(family_root / BUILD_MANIFEST, generated)
            staged[family_id] = paths + [family_root / BUILD_MANIFEST]
        _write_json(staging_root / SOURCE_INDEX_FILENAME, source_index)

        published: Dict[str, List[Path]] = {}
        for family_id, paths in staged.items():
            _swap_directory(staging_root / family_id, output_root / family_id)
            published[family_id] = [
                output_root / path.relative_to(staging_root) for path in paths
            ]
        _swap_file(staging_root / SOURCE_INDEX_FILENAME, output_root / SOURCE_INDEX_FILENAME)
        return published
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)
