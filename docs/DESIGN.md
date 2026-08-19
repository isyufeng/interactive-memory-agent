# Dataset Design

## Research target

The pilot tests whether a conversational system can maintain useful long-term memory
under a bounded online interface. It is not ordinary question answering over a complete
transcript. At every user turn, the system must decide what to store before it knows the
future query. Raw context is cleared at session boundaries, and only a short window of the
current session remains visible.

The capability chain is:

1. recognise durable information and avoid transient or forbidden storage;
2. represent tentative, active, unresolved, superseded, and retracted state;
3. revise memory when facts change without silently retaining stale live values;
4. retrieve the evidence required by the current request;
5. answer when state is sufficient and ask a targeted clarification when it is not;
6. update state after the clarification response;
7. behave differently for the same query when only the preceding history differs.

## Configuration-first construction

Episode-specific content never appears in Python. Every family has six authored files:

| File | Role |
|---|---|
| `episode.yaml` | Family identity, source lineage, artifact paths, generation mode, gold exposure |
| `scenario_card.yaml` | Persona-safe scenario, goals, entities, and narrative constraints |
| `memory_graph.json` | Canonical slots, memory units, validity windows, lineage, provenance |
| `session_plan.yaml` | Per-session purpose, required content, prohibited future facts, operations |
| `dialogue_draft.json` | The complete authored English multi-session dialogue |
| `steps_6_9.yaml` | Selective-write labels, deltas, states, branches, counterfactual derivations |

The current generator is `authored_draft`: it reads the dialogue draft through a provider
interface. A future model-backed generator can implement the same interface without any
family branch in the pipeline.

## Construction stages

The implemented path is:

1. load and schema-check the episode spec;
2. read selected sessions from the external source corpus and normalise them without
   inferring memory state;
3. validate scenario, graph, session plan, and source provenance;
4. load the authored dialogue and validate structure, evidence, and plan alignment;
5. schema-check and semantically validate lifecycle annotations;
6. derive counterfactual prefixes and complete hidden annotation bundles;
7. replay deltas to prove they reconstruct every gold state snapshot;
8. derive retrieval gold from validity windows and checkpoint requirements;
9. run position and memory-span audits to prevent fixed-position shortcuts;
10. publish an all-or-nothing review package;
11. project runtime-visible fields and place scoring gold in a separate hidden tree.

Every model in `artifacts.py` forbids unknown fields. Semantic validators then check
references, bidirectional lineage, temporal windows, slot vocabulary, storage coherence,
checkpoint agreement, counterfactual invariants, and replay consistency.

## Five-family pilot

The pilot deliberately covers different domains and lifecycle operations:

| Family | Domain | Notable lifecycle coverage |
|---|---|---|
| `family_0001` | Education and career planning | tentative state, supersession, unresolved/resolved state |
| `family_0002` | Parenting, commuting, and travel logistics | same-value confirmation and retraction |
| `family_0003` | Dog-behaviour research | expiration plus unresolved/resolved state |
| `family_0004` | Academic pet care | confirmation plus unresolved/resolved state |
| `family_0005` | Sustainable capsule clothing | retraction plus unresolved/resolved state |

Each family also carries A/B/C counterfactual variants. The trigger query is byte-identical
across variants while an allowed earlier turn changes the correct act. This separates
history-sensitive memory behaviour from a query-only shortcut.

## Determinism and review status

Construction output is byte-identical across rebuilds and working directories. Generated
artifacts contain no timestamps or machine paths; evaluation logs are diagnostics and may
contain both.

All five families remain pending independent dual review. The implementation treats every
validation failure as a hard build gate, but deterministic consistency is not a substitute
for final human semantic approval.

