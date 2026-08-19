"""Pydantic models for the step 1-9 construction artifacts.

These describe what the builder actually reads and writes, unlike `models.py`,
which describes the planned release format for step 11 packaging.

Every model forbids unknown keys. A misspelled field or a YAML flow mapping that
split on a comma is then a load-time error instead of a silently dropped value.
Models validate the loaded documents; the builder still writes the original
dicts, so artifact bytes never depend on model field order or defaults.
"""

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Re-exported so `from .artifacts import TURN_ID` keeps working; `vocabulary` owns them.
from .vocabulary import (  # noqa: F401
    AGENT_OPERATIONS,
    DIALOGUE_ACTS,
    FAMILY_ID,
    GOLD_OPERATIONS,
    LIFECYCLE_STATES,
    STORAGE_LABELS,
    TURN_ID,
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- step 1: episode spec -------------------------------------------------


class Seed(Strict):
    seed_id: str
    source_file: str
    selected_session_ids: List[str] = Field(min_length=1)
    derivation_type: str
    selected_elements: List[str] = Field(default_factory=list)
    elements_not_reused: List[str] = Field(default_factory=list)
    evidence_refs: List[str] = Field(default_factory=list)


class SpecArtifacts(Strict):
    scenario_card: str
    memory_graph: str
    session_plan: str
    lifecycle_annotations: Optional[str] = None


class DialogueGeneration(Strict):
    mode: str
    draft_file: Optional[str] = None
    language: Optional[str] = None
    prompt_version: Optional[str] = None


class GoldExposure(Strict):
    """Who has seen this family's complete gold, and is therefore disqualified as a
    system under test.

    The dialogue is model-generated and the critic pass is model-run, so at least two
    models already hold the answers. Without this record a future evaluation cannot
    distinguish memory ability from having seen the data. Kept on the hidden side of
    the release, never published.
    """

    actor: str
    actor_type: Literal["model", "human"]
    role: Literal["generator", "llm_critic", "human_reviewer", "arbiter"]
    steps: List[str] = Field(default_factory=list)
    scope: Literal["full_gold", "dialogue_only", "annotations_only", "public_only"]
    date: Optional[str] = None
    eligible_as_system_under_test: bool = False
    note: Optional[str] = None


class EpisodeSpec(Strict):
    spec_version: str
    family_id: str = Field(pattern=FAMILY_ID)
    episode_id: str
    seed: Seed
    artifacts: SpecArtifacts
    dialogue_generation: DialogueGeneration
    gold_exposure: List[GoldExposure] = Field(default_factory=list)
    review_status: Optional[str] = None


# --- step 2: scenario card ------------------------------------------------


class RelatedPerson(Strict):
    entity_id: str
    relation: str


class Persona(Strict):
    user_id: str
    name: str
    age_range: Optional[str] = None
    occupation: Optional[str] = None
    communication_style: Union[str, List[str], None] = None
    stable_attributes: Any = None
    related_people: List[RelatedPerson] = Field(default_factory=list)


class CriticalSlot(Strict):
    slot: str
    type: Optional[str] = None
    initial_state: Optional[str] = None
    lifecycle: Any = None


class PlannedSession(Strict):
    session_id: int = Field(ge=1)
    purpose: str
    facts_revealed: List[str] = Field(min_length=1)


class ScenarioCard(Strict):
    # build_episode accepts either key, so the schema must too.
    episode_family_id: Optional[str] = Field(default=None, pattern=FAMILY_ID)
    family_id: Optional[str] = Field(default=None, pattern=FAMILY_ID)
    seed_id: Optional[str] = None
    persona: Persona
    long_term_context: Dict[str, Any] = Field(default_factory=dict)
    critical_memory_slots: List[CriticalSlot] = Field(default_factory=list)
    optional_information: Any = None
    transient_information: Any = None
    source_reuse_policy: Dict[str, Any] = Field(default_factory=dict)
    planned_sessions: List[PlannedSession] = Field(min_length=1)
    review_status: Optional[str] = None

    @model_validator(mode="after")
    def exactly_one_family_id(self):
        if not (self.episode_family_id or self.family_id):
            raise ValueError("scenario card needs episode_family_id or family_id")
        return self


# --- step 3: memory graph -------------------------------------------------


class Provenance(Strict):
    derivation_type: str
    episode_evidence_turns: List[str] = Field(min_length=1)
    episode_evidence_keywords: List[str] = Field(default_factory=list)
    original_source_turn_refs: List[str] = Field(default_factory=list)
    inspiration_source_turn_refs: List[str] = Field(default_factory=list)
    source_supported: bool
    design_reason: Optional[str] = None


class MemoryUnit(Strict):
    memory_id: str
    slot: str
    entity: str
    attribute: str
    value: Any
    status: str
    valid_from: str = Field(pattern=TURN_ID)
    valid_until: Optional[str] = Field(default=None, pattern=TURN_ID)
    supersedes: List[str] = Field(default_factory=list)
    superseded_by: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    source_turns: List[str] = Field(min_length=1)
    provenance: Provenance
    storage_priority: Optional[str] = None
    reason: Optional[str] = None


class GraphCheckpoint(Strict):
    checkpoint_id: str
    after_turn_id: Optional[str] = Field(default=None, pattern=TURN_ID)
    active_memory_ids: List[str] = Field(default_factory=list)
    tentative_memory_ids: List[str] = Field(default_factory=list)
    unresolved_slots: List[str] = Field(default_factory=list)


class SlotRefinement(Strict):
    canonical_slot: str
    description: Optional[str] = None


class Relation(Strict):
    relation: str
    from_: Any = Field(default=None, alias="from")
    to: Any = None

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class MemoryGraph(Strict):
    family_id: str = Field(pattern=FAMILY_ID)
    memory_units: List[MemoryUnit] = Field(min_length=1)
    checkpoints: List[GraphCheckpoint] = Field(default_factory=list)
    slot_refinements: Dict[str, SlotRefinement] = Field(default_factory=dict)
    must_not_store_turns: List[str] = Field(default_factory=list)
    relations: List[Relation] = Field(default_factory=list)
    provenance_policy: Dict[str, Any] = Field(default_factory=dict)
    lineage_summary: Dict[str, Any] = Field(default_factory=dict)
    graph_version: Optional[str] = None
    review_status: Optional[str] = None


# --- step 4: session plan -------------------------------------------------


class SessionStyle(Strict):
    turn_count: str
    explicitness: Optional[str] = None
    topic_shift_count: Optional[int] = None
    user_initiated: Optional[bool] = None


class PlannedSessionDetail(Strict):
    session_id: int = Field(ge=1)
    purpose: str
    must_include: List[str] = Field(min_length=1)
    operations: List[str] = Field(min_length=1)
    must_not_include: List[str] = Field(default_factory=list)
    style: SessionStyle
    date: Optional[str] = None


class SessionPlan(Strict):
    family_id: str = Field(pattern=FAMILY_ID)
    sessions: List[PlannedSessionDetail] = Field(min_length=1)
    generation_language: Optional[str] = None
    timeline_intervals_days: Any = None
    review_status: Optional[str] = None


# --- step 5: dialogue -----------------------------------------------------


class Turn(Strict):
    turn_id: str = Field(pattern=TURN_ID)
    speaker: str
    text: str = Field(min_length=1)
    image_ids: List[str] = Field(default_factory=list)
    source_turn_refs: List[str] = Field(default_factory=list)
    derivation: Optional[str] = None


class DialogueSession(Strict):
    session_id: int = Field(ge=1)
    turns: List[Turn] = Field(min_length=1)
    date: Optional[str] = None
    session_purpose: Optional[str] = None


class Dialogue(Strict):
    family_id: str = Field(pattern=FAMILY_ID)
    episode_id: str
    sessions: List[DialogueSession] = Field(min_length=1)
    persona: Optional[Persona] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)
    images: List[Any] = Field(default_factory=list)
    language: Optional[str] = None


# --- steps 6-9: lifecycle annotations -------------------------------------

# The operation and label vocabularies live in `vocabulary.py`, imported above.
GoldOperation = Literal[GOLD_OPERATIONS]  # type: ignore[valid-type]
StorageLabel = Literal[STORAGE_LABELS]  # type: ignore[valid-type]



class Candidate(Strict):
    candidate_id: str
    storage_label: StorageLabel
    gold_operation: GoldOperation
    entity: Optional[str] = None
    attribute: Optional[str] = None
    value: Any = None
    lifecycle: Optional[str] = None
    memory_id: Optional[str] = None
    reason: Optional[str] = None


class CandidateTurn(Strict):
    turn_id: str = Field(pattern=TURN_ID)
    candidates: List[Candidate] = Field(default_factory=list)
    reason: Optional[str] = None


class Delta(Strict):
    op: GoldOperation
    target: str
    source: List[str] = Field(default_factory=list)
    old_memory_id: Optional[str] = None
    old_memory_ids: List[str] = Field(default_factory=list)
    new_memory_id: Optional[str] = None
    new_value: Any = None
    invalid_values: List[Any] = Field(default_factory=list)
    reason: Optional[str] = None
    # Where the retired ids land: the `superseded` bucket (history kept, still costs
    # budget) or `retracted` (slot purged). Declared rather than inferred from `op`,
    # so replay stays op-agnostic. Omitted means `superseded`.
    retirement: Optional[Literal["superseded", "retracted"]] = None


class DeltaCheckpoint(Strict):
    checkpoint: str
    gold_delta: List[Delta] = Field(min_length=1)


class GoldState(Strict):
    checkpoint: str
    after_turn_id: str = Field(pattern=TURN_ID)
    active: Dict[str, Union[str, List[str]]] = Field(default_factory=dict)
    tentative: Dict[str, Union[str, List[str]]] = Field(default_factory=dict)
    unresolved: Dict[str, Union[str, List[str]]] = Field(default_factory=dict)
    superseded: List[str] = Field(default_factory=list)
    # protocol §4: gold replay buckets map one-to-one onto MemoryRecord.status, which
    # includes `retracted`. Without this the purged ids have to hide in `superseded`.
    retracted: List[str] = Field(default_factory=list)


class BranchCondition(Strict):
    dialogue_act: str
    target_intersects: List[str] = Field(default_factory=list)
    target_disjoint: List[str] = Field(default_factory=list)


class BranchReply(Strict):
    text: str = Field(min_length=1)
    turn_id: Optional[str] = Field(default=None, pattern=TURN_ID)


class Branch(Strict):
    condition: BranchCondition
    next_user_turn: BranchReply
    resulting_delta: Optional[Delta] = None
    error_label: Optional[str] = None


class ClarificationCheckpoint(Strict):
    checkpoint_id: str
    user_turn_id: str = Field(pattern=TURN_ID)
    clarification_required: bool
    gold_dialogue_act: str
    reason_code: Optional[str] = None
    reason: Optional[str] = None
    required_slots: List[str] = Field(default_factory=list)
    accepted_targets: List[str] = Field(default_factory=list)
    branches: Dict[str, Branch] = Field(default_factory=dict)
    expected_answer_slots: Dict[str, Any] = Field(default_factory=dict)
    invalid_values: List[Any] = Field(default_factory=list)
    # Content-level aliases for §14.6 surface matching, keyed by slot name or by the
    # invalid value itself. Format-level variants (ISO dates, clock times) are derived
    # in response_match.py; anything that needs episode knowledge belongs here, in the
    # spec, so no episode content leaks into src/.
    answer_surface_forms: Dict[str, List[str]] = Field(default_factory=dict)


class AnnotationDerivation(Strict):
    remove_memory_ids: List[str] = Field(default_factory=list)
    memory_unit_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    memory_unit_additions: List[MemoryUnit] = Field(default_factory=list)
    candidate_turn_replacements: List[CandidateTurn] = Field(default_factory=list)
    delta_checkpoint_replacements: List[DeltaCheckpoint] = Field(default_factory=list)
    gold_state_replacements: List[GoldState] = Field(default_factory=list)
    # Singular form kept for specs that only repair the trigger checkpoint; the plural form
    # is needed whenever a turn_replacement also invalidates an earlier checkpoint's reason.
    clarification_checkpoint_replacement: Optional[ClarificationCheckpoint] = None
    clarification_checkpoint_replacements: List[ClarificationCheckpoint] = Field(
        default_factory=list
    )


class Variant(Strict):
    variant_id: str
    episode_id: str
    condition: str
    expected_act: str
    turn_replacements: Dict[str, str] = Field(default_factory=dict)
    required_slots: List[str] = Field(default_factory=list)
    expected_answer_slots: Dict[str, Any] = Field(default_factory=dict)
    invalid_values: List[Any] = Field(default_factory=list)
    gold_state_at_trigger: Dict[str, Any] = Field(default_factory=dict)
    annotation_derivation: AnnotationDerivation = Field(default_factory=AnnotationDerivation)


class CounterfactualFamily(Strict):
    counterfactual_variable: str
    base_variant_id: str
    trigger_turn_id: str = Field(pattern=TURN_ID)
    invariant_query_text: str = Field(min_length=1)
    allowed_changed_turn_ids: List[str] = Field(default_factory=list)
    variants: List[Variant] = Field(min_length=2)


class LifecycleAnnotations(Strict):
    family_id: str = Field(pattern=FAMILY_ID)
    candidate_memory_turns: List[CandidateTurn] = Field(min_length=1)
    memory_deltas: List[DeltaCheckpoint] = Field(default_factory=list)
    gold_states: List[GoldState] = Field(default_factory=list)
    clarification_checkpoints: List[ClarificationCheckpoint] = Field(min_length=2)
    counterfactual_family: CounterfactualFamily
    annotation_version: Optional[str] = None
    review_status: Optional[str] = None


ARTIFACT_MODELS = {
    "episode_spec": EpisodeSpec,
    "scenario_card": ScenarioCard,
    "memory_graph": MemoryGraph,
    "session_plan": SessionPlan,
    "dialogue": Dialogue,
    "lifecycle_annotations": LifecycleAnnotations,
}


def validate_artifact(kind: str, document: Any) -> None:
    """Raise ValueError with the artifact named, so batch errors stay traceable."""
    try:
        ARTIFACT_MODELS[kind].model_validate(document)
    except Exception as exc:
        raise ValueError(f"{kind} does not match its schema: {exc}") from exc
