"""Orchestration: turn one episode spec into a validated review package.

The stages live in dedicated modules; this file wires them together and owns no
family-specific knowledge. Reading order:

    load_episode_spec -> build_episode -> normalize_seed
      -> validators.graph / validators.dialogue / validators.lifecycle
      -> counterfactual.build_counterfactual_variants
      -> counterfactual.derive_variant_annotation_bundle
      -> validators.variants.validate_variant_annotation_bundle
      -> writers.write_review_package
      -> build_all
"""

import json
from pathlib import Path

import yaml
from typing import Any, Dict, List, Optional

from .artifacts import validate_artifact
from .counterfactual import build_counterfactual_variants, derive_variant_annotation_bundle
from .generation import GENERATORS
from .normalization import normalize_seed
from .position_audit import (
    audit_answer_slot_memory_coverage,
    audit_corpus_session_patterns,
    audit_position_diversity,
    load_dataset_policy,
)
from .retrieval import derive_retrieval_gold
from .source_index import SOURCE_INDEX_FILENAME, build_source_index, index_source_file
from .validators import (
    declared_slots,
    validate_counterfactual_outputs,
    validate_dialogue,
    validate_episode_evidence_keywords,
    validate_lifecycle_annotations,
    validate_memory_graph,
    validate_original_source_refs,
    validate_plan_alignment,
    validate_turn_references,
    validate_variant_annotation_bundle,
)
from .writers import load_yaml, publish_review_packages, repo_relative, sha256

__all__ = [
    "GENERATORS",
    "SOURCE_INDEX_FILENAME",
    "build_all",
    "build_counterfactual_variants",
    "build_episode",
    "build_source_index",
    "declared_slots",
    "derive_variant_annotation_bundle",
    "index_source_file",
    "load_episode_spec",
    "normalize_seed",
    "prepare_episode",
    "publish_review_packages",
    "validate_artifact",
    "validate_counterfactual_outputs",
    "validate_dialogue",
    "validate_episode_evidence_keywords",
    "validate_lifecycle_annotations",
    "validate_memory_graph",
    "validate_original_source_refs",
    "validate_plan_alignment",
    "validate_turn_references",
    "validate_variant_annotation_bundle",
]


def load_episode_spec(spec_path: Path) -> Dict[str, Any]:
    spec = load_yaml(spec_path)
    validate_artifact("episode_spec", spec)
    if not spec["episode_id"].startswith(spec["family_id"] + "_"):
        raise ValueError("episode_id must belong to family_id")
    return spec



def prepare_episode(
    spec_path: Path,
    source_root: Path,
    source_index: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate one spec and assemble its artifacts without touching the output.

    Preparation is separated from publication so a batch can fail before anything
    on disk changes. ``source_index`` lets a batch scan the corpus once and share
    the result across families.
    """
    spec_path = spec_path.resolve()
    spec_dir = spec_path.parent
    spec = load_episode_spec(spec_path)
    seed_cfg = spec["seed"]
    seed_path = source_root / "data/dialog" / seed_cfg["source_file"]
    if not seed_path.is_file():
        raise FileNotFoundError(seed_path)
    source_data = json.loads(seed_path.read_text(encoding="utf-8"))
    normalized = normalize_seed(
        source_data, seed_cfg["seed_id"], seed_cfg["selected_session_ids"]
    )
    artifacts = spec["artifacts"]
    scenario = load_yaml(spec_dir / artifacts["scenario_card"])
    graph = json.loads((spec_dir / artifacts["memory_graph"]).read_text(encoding="utf-8"))
    plan = load_yaml(spec_dir / artifacts["session_plan"])
    # Schema first: a stray or misspelled key becomes a load-time error rather
    # than a value the hand-written validators never look at.
    validate_artifact("scenario_card", scenario)
    validate_artifact("memory_graph", graph)
    validate_artifact("session_plan", plan)
    for name, value in (("scenario", scenario), ("graph", graph), ("plan", plan)):
        value_family = value.get("episode_family_id", value.get("family_id"))
        if value_family != spec["family_id"]:
            raise ValueError(f"{name} family ID differs from episode spec")
    validate_memory_graph(graph)
    validate_original_source_refs(graph, normalized)
    validate_plan_alignment(scenario, plan)
    mode = spec["dialogue_generation"]["mode"]
    if mode not in GENERATORS:
        raise ValueError(f"unsupported dialogue generation mode: {mode}")
    dialogue = GENERATORS[mode].generate(spec, scenario, graph, plan, spec_dir)
    validate_artifact("dialogue", dialogue)
    dialogue_report = validate_dialogue(dialogue, graph, plan)
    base_turn_ids = {
        turn["turn_id"] for session in dialogue["sessions"] for turn in session["turns"]
    }
    turn_reference_errors = validate_turn_references(graph["memory_units"], base_turn_ids, "graph")
    if turn_reference_errors:
        raise ValueError(f"memory graph turn references invalid: {turn_reference_errors}")
    evidence_errors = validate_episode_evidence_keywords(graph["memory_units"], dialogue)
    dialogue_report["evidence_grounding"] = {
        "passed": not evidence_errors,
        "checked_memory_units": len(graph["memory_units"]),
        "checked_keywords": sum(
            len(unit.get("provenance", {}).get("episode_evidence_keywords", []))
            for unit in graph["memory_units"]
        ),
        "errors": evidence_errors,
    }
    if evidence_errors:
        raise ValueError(f"memory graph dialogue evidence invalid: {evidence_errors}")
    lifecycle_annotations: Optional[Dict[str, Any]] = None
    lifecycle_report: Optional[Dict[str, Any]] = None
    variants: Dict[str, Dict[str, Any]] = {}
    variant_annotation_bundles: Dict[str, Dict[str, Any]] = {}
    variant_annotation_reports: Dict[str, Dict[str, Any]] = {}
    annotation_file = artifacts.get("lifecycle_annotations")
    if annotation_file:
        lifecycle_annotations = load_yaml(spec_dir / annotation_file)
        validate_artifact("lifecycle_annotations", lifecycle_annotations)
        lifecycle_report = validate_lifecycle_annotations(lifecycle_annotations, dialogue, graph)
        if not lifecycle_report["passed"]:
            raise ValueError(f"steps 6-9 annotations invalid: {lifecycle_report['errors']}")
        variants = build_counterfactual_variants(dialogue, lifecycle_annotations)
        counterfactual_errors = validate_counterfactual_outputs(
            dialogue, lifecycle_annotations, variants
        )
        lifecycle_report["errors"].extend(counterfactual_errors)
        lifecycle_report["passed"] = not lifecycle_report["errors"]
        if counterfactual_errors:
            raise ValueError(f"counterfactual output invalid: {counterfactual_errors}")
        variant_specs = {
            item["variant_id"]: item
            for item in lifecycle_annotations["counterfactual_family"]["variants"]
        }
        for variant_id, variant_episode in variants.items():
            bundle = derive_variant_annotation_bundle(
                graph,
                lifecycle_annotations,
                variant_specs[variant_id],
                variant_episode,
            )
            report = validate_variant_annotation_bundle(bundle, variant_episode, base_turn_ids)
            if not report["passed"]:
                raise ValueError(
                    f"variant {variant_id} annotation bundle invalid: {report['errors']}"
                )
            variant_annotation_bundles[variant_id] = bundle
            variant_annotation_reports[variant_id] = report

    index = (
        source_index
        if source_index is not None
        else build_source_index(source_root / "data/dialog")
    )
    index_row = next(row for row in index if row["source_file"] == seed_cfg["source_file"])
    selection = {
        **seed_cfg,
        "source_dataset": "Mem-Gallery",
        "automatic_analysis": index_row,
        "license_checked": (source_root / "LICENSE").is_file(),
        "review_status": spec.get("review_status", "pending_human_review"),
    }
    manifest = {
        "spec_version": spec["spec_version"],
        "family_id": spec["family_id"],
        "source_dataset": "Mem-Gallery",
        "source_file": seed_cfg["source_file"],
        "source_file_sha256": sha256(seed_path),
        "construction_spec": repo_relative(spec_path),
        "construction_spec_sha256": sha256(spec_path),
        "source_index": SOURCE_INDEX_FILENAME,
    }
    package = {
        "manifest": manifest,
        "selection": selection,
        "normalized": normalized,
        "gold_exposure": {
            "family_id": spec["family_id"],
            "policy": (
                "Any actor listed with scope full_gold has seen the answers and is not "
                "eligible as a system under test for this family."
            ),
            "actors": spec.get("gold_exposure", []),
        },
        "scenario": scenario,
        "graph": graph,
        "plan": plan,
        "dialogue": dialogue,
        "dialogue_report": dialogue_report,
        "source_index": index,
    }
    lifecycle = None
    if lifecycle_annotations is not None and lifecycle_report is not None:
        project_root = next(
            parent for parent in spec_path.parents if (parent / "pyproject.toml").is_file()
        )
        policy = load_dataset_policy(project_root / "specs/dataset_construction_policy.yaml")
        position_audit = audit_position_diversity(
            spec["family_id"], dialogue, graph, lifecycle_annotations, policy
        )
        if position_audit["enforced"] and not position_audit["passed"]:
            failed = [name for name, passed in position_audit["checks"].items() if not passed]
            raise ValueError(f"position-diversity policy failed: {failed}")
        # A slot whose only answer test sits inside the raw context window is never
        # actually remembered by anyone; see position_audit for the full rationale.
        limits_path = project_root / "specs/runtime_limits.yaml"
        recent_limit = 4
        if limits_path.is_file():
            recent_limit = (
                (yaml.safe_load(limits_path.read_text(encoding="utf-8")) or {})
                .get("runtime_limits", {})
                .get("recent_context_limit", 4)
            )
        coverage = audit_answer_slot_memory_coverage(
            lifecycle_annotations, graph, dialogue, recent_limit, policy
        )
        position_audit["answer_slot_memory_coverage"] = coverage
        if not coverage["passed"]:
            raise ValueError(
                "answer-slot memory coverage failed: "
                f'{coverage["memory_blind_slots"]} have no cross-window answer test '
                f'(threshold {coverage["threshold"]})'
            )
        lifecycle = {
            "annotations": lifecycle_annotations,
            "retrieval_gold": derive_retrieval_gold(
                graph,
                {"checkpoints": lifecycle_annotations["clarification_checkpoints"]},
                dialogue,
            ),
            "report": lifecycle_report,
            "variants": variants,
            "bundles": variant_annotation_bundles,
            "reports": variant_annotation_reports,
            "position_audit": position_audit,
        }
    return {
        "family_id": spec["family_id"],
        "package": package,
        "lifecycle": lifecycle,
        "source_index": index,
    }


def build_episode(
    spec_path: Path,
    source_root: Path,
    output_root: Path,
    source_index: Optional[List[Dict[str, Any]]] = None,
) -> List[Path]:
    """Build one spec and publish it; the output is replaced only on success."""
    build = prepare_episode(spec_path, source_root, source_index)
    published = publish_review_packages(
        output_root, {build["family_id"]: build}, build["source_index"]
    )
    return published[build["family_id"]]


def build_all(spec_root: Path, source_root: Path, output_root: Path) -> Dict[str, List[Path]]:
    """Build every episode spec below spec_root; suitable for 10+ episode batches."""
    specs = sorted(spec_root.glob("*/episode.yaml"))
    if not specs:
        raise ValueError(f"no episode specs found below {spec_root}")
    index = build_source_index(source_root / "data/dialog")
    # Prepare every family first: one bad spec must not leave the batch half
    # published, with some families rebuilt and others stale.
    builds: Dict[str, Dict[str, Any]] = {}
    for path in specs:
        family_id = load_episode_spec(path)["family_id"]
        try:
            builds[family_id] = prepare_episode(path, source_root, index)
        except Exception as exc:
            # Checkpoint and turn IDs repeat across families, so an unattributed
            # message cannot be traced back to a spec in a large batch.
            raise ValueError(f"{family_id} ({path}) failed to build: {exc}") from exc
    project_root = next(
        parent for parent in spec_root.resolve().parents if (parent / "pyproject.toml").is_file()
    )
    policy = load_dataset_policy(project_root / "specs/dataset_construction_policy.yaml")
    corpus_audit = audit_corpus_session_patterns(
        {
            family_id: build["lifecycle"]["annotations"]
            for family_id, build in builds.items()
            if build.get("lifecycle") is not None
        },
        policy,
    )
    if corpus_audit["enforced"] and not corpus_audit["passed"]:
        raise ValueError(
            "corpus session-pattern diversity failed: "
            f"max ratio {corpus_audit['max_identical_pattern_ratio']} exceeds "
            f"{corpus_audit['threshold']}"
        )
    for build in builds.values():
        if build.get("lifecycle") is not None:
            build["lifecycle"]["position_audit"][
                "corpus_session_pattern_audit"
            ] = corpus_audit
    return publish_review_packages(output_root, builds, index)
