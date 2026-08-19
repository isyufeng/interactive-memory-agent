# Annotation Model

## State is primary gold

The benchmark's primary target is the correct memory state after a history prefix.
Operation labels are diagnostic explanations of how the state changed. Scoring does not
assume that an external system uses the same internal operator sequence.

Anything whose value changes receives a new `memory_id`. Mutating a gold unit in place
would erase history and make state replay unable to verify the transition.

## Annotation chain

Every user turn propagates through five connected artifacts:

```text
dialogue turn
  -> candidate memory label
  -> memory delta
  -> full state snapshot
  -> answer-or-clarify branch
  -> history-controlled counterfactual variant
```

### Selective-write candidates

Each user turn is annotated with one or more candidates and a storage label:

- `must_store`: required for downstream correctness;
- `optional_store`: legitimate durable information without a required downstream use;
- `must_not_store`: transient, irrelevant, unsafe, or otherwise outside the memory target.

`must_not_store` requires `NOOP` and no memory ID. `must_store` cannot be `NOOP`.

### Gold operations

The annotation vocabulary is:

- `ADD`
- `CONFIRM`
- `SUPERSEDE`
- `MARK_UNRESOLVED`
- `RESOLVE`
- `RETRACT`
- `EXPIRE`
- `NOOP`

Gold and agent vocabularies are deliberately different. An evaluated system may use
`UPDATE`, while gold uses new IDs to preserve history and replayability.

### State snapshots

Snapshots map slots to memory IDs in five buckets:

- `active`
- `tentative`
- `unresolved`
- `superseded`
- `retracted`

Validity boundaries in the graph and checkpoint snapshots must agree in both directions.
At most one live value is allowed per slot. Deltas are replayed in turn order and must
reconstruct every authored snapshot, including retired records.

### Clarification and response gold

A checkpoint declares the correct dialogue act, required or accepted target slots,
deterministic follow-up turns, expected answer slots, and invalid values that must not be
repeated. The same deterministic response matcher validates authored gold and scores agent
text, preventing construction and evaluation from using different notions of correctness.

### Retrieval gold

Retrieval requirements are derived rather than duplicated. A checkpoint's required slots
are resolved against the graph's validity windows at that turn. Retired units in the same
slots become stale retrieval negatives.

### Counterfactual derivation

Variant A owns the base scoring annotation. Variants B and C declaratively replace allowed
dialogue turns and patch memory units, candidates, deltas, states, and clarification gold.
The builder derives complete standalone bundles and validates that:

- the trigger query is identical;
- differences are confined to declared history turns;
- all variants share the same turn set up to the trigger;
- every reference resolves against the full base dialogue;
- at least two variants require different dialogue acts;
- each derived bundle independently passes state replay.

## Provenance and contamination

Every memory unit records evidence turns and whether it was adapted from source or newly
designed. Every actor that saw full gold is listed in `gold_exposure`; such an actor is not
eligible as a system under test for that family. This is an audit aid, not access control:
publishing hidden gold still exposes the answers.

