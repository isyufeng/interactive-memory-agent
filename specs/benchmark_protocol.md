# Benchmark Protocol

Protocol version: `0.2.0`  
Dataset status: research pilot; all five families are pending independent dual review.

## Runtime visibility

The system under test receives only the released runtime payload. Persona, provenance,
construction metadata, expected acts, counterfactual labels, and all scoring annotations
remain hidden.

A published episode has exactly these keys:

```text
item_id, language, user_id, sessions, images
```

Sessions contain only `session_id`, `date`, and `turns`. Turns contain only `turn_id`,
`speaker`, `text`, and `image_ids`. `validators/release.py` enforces the exact key sets.

## Online context and memory

Raw text from an earlier session is never visible in a later session. Within the current
session, only the bounded recent window is visible. The runner owns the memory store; an
agent receives a query interface and proposes operations through its turn output. This
makes the scored state the state that actually crossed the benchmark memory boundary.

Runtime values are defined only in `runtime_limits.yaml`. The pilot values were measured
against the deterministic oracle but are not declared frozen.

## Operation vocabularies

Gold annotations use:

```text
ADD, CONFIRM, SUPERSEDE, MARK_UNRESOLVED, RESOLVE, RETRACT, EXPIRE, NOOP
```

Systems under test use:

```text
ADD, UPDATE, SUPERSEDE, MARK_UNRESOLVED, RESOLVE, RETRACT, NOOP
```

The vocabularies need not match. Gold preserves changed values under new memory IDs so
state replay can verify history. Agent-side `UPDATE` intentionally represents destructive
in-place overwrite and feeds a diagnostic metric.

## Memory states and capacity

Live records have `active`, `tentative`, or `unresolved` status. Retired records are
`superseded` or `retracted`. Superseded history remains retained and consumes capacity;
retraction purges the slot and frees capacity. The design therefore exposes a measurable
trade-off between retaining history and conserving room.

Record IDs are assigned by the API. Agents never see gold memory IDs, so evaluation maps
records using slots and values. Search returns live records only and silently respects the
per-turn retrieval cap.

## Output contract

Every agent turn returns an object conforming to `agent_output.schema.json`. The operation
list can specify a target slot, value, desired live status, retired slots, and evidence.
The runner validates this contract and records violations without granting credit.

## Gold exposure

Every family records actors that saw full hidden annotations. An identified actor on that
list is ineligible for evaluation on the family. This mechanism documents known exposure;
it cannot make publicly committed hidden gold secret.

## Metrics and reporting

Deterministic metrics cover selective writing, state maintenance, retrieval, clarification,
response facts, stale-value citations, and history-controlled counterfactual acts. Results
are reported as paired capability measures, not a composite total. Judge-based response
quality is outside the implemented deterministic protocol. See `docs/EVALUATION.md`.

