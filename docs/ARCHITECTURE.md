# Architecture

The package has a one-way dependency graph:

```text
CLI entry point
  -> construction and release
       -> annotation derivation and validation
            -> shared schemas, vocabulary, response matching

evaluation and reporting
  -> shared schemas, vocabulary, response matching
  -> released public/hidden files only
```

## Build layer

- `construction.py` orchestrates preparation and all-or-nothing publication.
- `normalization.py` selects source sessions without lifecycle inference.
- `generation.py` defines the provider boundary and authored-draft implementation.
- `source_index.py` creates corpus-level source metadata.
- `writers.py` owns deterministic review-package layout and serialization.
- `release.py` creates the public/hidden evaluator bundle.

## Annotation layer

- `counterfactual.py` derives history-controlled variants and scoring bundles.
- `retrieval.py` derives per-turn retrieval targets.
- `position_audit.py` detects fixed position and memory-span shortcuts.
- `validators/` enforces graph, dialogue, lifecycle, replay, variant, and release rules.

## Evaluation layer

- `eval/memory_api.py` implements the runner-owned bounded store.
- `eval/runner.py` streams sessions, resets raw context, validates output, and snapshots state.
- `eval/baselines.py` provides four deterministic calibration behaviours.
- `eval/probe.py` shares one scoring loop between baselines and external agents.
- `eval/run_log.py` records turn evidence, findings, final memory, snapshots, and provenance.
- `eval/report.py` aggregates released families into JSON and English Markdown.
- `eval/llm_agent.py` and `eval/mem0_agent.py` are optional provider adapters.

Evaluation does not import build or annotation modules. It reads the same released package
that a private evaluator can deploy, which prevents scoring from depending on construction
internals unavailable at evaluation time. `tests/test_architecture.py` enforces the layer
boundaries by parsing relative imports.

