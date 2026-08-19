# Evaluation Protocol

## Online boundary

The runner owns the memory store. An agent receives a read-only query handle plus a bounded
window of the current session. Previous-session text is unavailable; durable information
must cross the boundary through declared memory operations. Writes are journaled and
capacity failures are recorded rather than aborting a run.

Default limits are defined in `specs/runtime_limits.yaml`:

- recent raw context: four turns;
- retained memory capacity: twenty records, including superseded history;
- maximum retrieval per turn: eight live records;
- raw context resets at every session boundary.

These values are measured pilot settings and remain subject to protocol approval.

## Agent contract

For every user turn, `observe()` returns:

- `assistant_text`;
- a `RESPOND` or `ASK_CLARIFICATION` dialogue act and target slots;
- memory operations using the agent-side vocabulary;
- IDs of retrieved records used for the answer.

The exact JSON contract is `specs/agent_output.schema.json`. A malformed provider response
is converted by reference adapters into a no-op turn so a paid run can finish; the failure
remains visible in the aggregate report and diagnostic log.

## Metrics

Metrics are reported as a capability profile, never a single total score.

### Selective writing

- `critical_memory_recall`: required writes filed under resolvable gold slots;
- `critical_memory_recall_by_value`: required values written regardless of slot name;
- `do_not_store_violation_rate`: forbidden gold slots written;
- `do_not_store_turn_violation_rate`: any write on a turn where every candidate is forbidden;
- retained/live record counts and budget violations.

Slot-keyed and value-keyed recall answer different questions and must be reported together.

### State maintenance

- checkpoint precision, recall, and F1;
- stale-memory rate;
- superseded retention;
- retracted-still-held rate;
- tentative-as-confirmed rate;
- destructive in-place updates.

### Retrieval

- evidence recall and precision at the protocol cap;
- hit rate;
- stale-evidence ratio.

### Clarification and response

- necessary clarification recall;
- unnecessary clarification rate;
- clarification target accuracy;
- deterministic answer-slot accuracy, separated into facts still in raw context and facts
  that require memory;
- stale-value reference rate.

Personalisation, naturalness, and general hallucination require a judge and are deliberately
not implemented. A missing text response yields `null`, not zero, for text-only metrics.

### Counterfactual behaviour

Act accuracy is scored across A/B/C histories with an identical trigger query. Because two
variants may share the same act, always inspect per-variant results rather than interpreting
the aggregate against a zero baseline.

## Calibration baselines

- `oracle`: follows gold operations and should reach perfect deterministic correctness;
- `no_memory`: stores nothing;
- `store_all`: stores candidates without lifecycle maintenance;
- `stale_memory`: stores but deliberately fails to retire stale values.

Write recall must be paired with do-not-store violations. Clarification recall must be
paired with unnecessary clarification. Each metric alone rewards a degenerate strategy.

## Repeated real-system runs

Provider-backed systems should run at least three repetitions per family. Only combine
scores when both public and hidden release digests match. A public digest change means the
agent saw different dialogue; a hidden digest change means scoring gold changed.

Always keep diagnostic logs. They contain per-turn output, accepted and rejected writes,
scoring findings, final memory, checkpoint snapshots, adapter failures, and optional raw
framework events. Environment files and API keys must never enter those logs or Git.

## Mem0 adapter scope

The included adapter targets Mem0 0.1.x/1.0.x and the project pins `mem0ai==1.0.9`. Mem0
2.x replaced the update decision loop with an additive pipeline and is intentionally
rejected rather than silently producing incomparable results. The adapter mirrors actual
Mem0 events into the benchmark store and uses Mem0's own retrieval; it does not invent
missing lifecycle decisions.

