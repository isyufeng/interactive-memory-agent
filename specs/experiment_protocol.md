# Experiment Protocol

This protocol applies to the five-family pilot.

## Experimental unit

The independent variable is the memory architecture or complete agent system. Evidence is
reported at three levels:

- user turns for selective-write behaviour;
- checkpoints for state, retrieval, clarification, and response correctness;
- A/B/C items for counterfactual acts.

Gold and runner behaviour are deterministic. Provider systems are not necessarily
reproducible even at temperature zero, so run at least three repetitions per family.

## Required controls

Run the four deterministic baselines before interpreting a real system. The oracle is an
integrity check; the other three calibrate no memory, indiscriminate storage, and stale
state maintenance. A scorer or data edit that lowers oracle deterministic correctness must
be resolved before comparing systems.

Always provide an actor ID for the exposure check. Use a fresh system instance for the full
episode and every variant. Preserve raw run logs and the public/hidden release digests.

## Reading metrics

Do not report a single total score. Report every family, then descriptive macro summaries.
Read these pairs together:

- critical-memory recall with do-not-store violation rates;
- necessary-clarification recall with unnecessary-clarification rate;
- answer accuracy from memory with evidence retrieval recall;
- state F1 with stale-memory and superseded-retention diagnostics.

Response accuracy is separated into facts still inside the recent context window and facts
that must come from long-term memory. The latter is the relevant memory signal.

## Comparability

Only aggregate runs with identical public and hidden digests. A changed public digest means
the system saw different input. A changed hidden digest leaves behaviour comparable but
invalidates score aggregation.

## Scope of conclusions

Five families constitute a pilot. The data can reveal gross failure modes and validate an
evaluation pipeline, but it does not support small percentage-point claims or broad domain
generalisation. All gold remains pending independent dual review, which must be stated in
any result report.

