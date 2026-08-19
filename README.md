# Interactive Memory Lifecycle Pilot

This repository is an English, standalone research slice for `family_0001` through
`family_0005`. It preserves the complete implemented path from dataset design and
authored dialogue construction through lifecycle annotation, validation, public/hidden
packaging, online evaluation, diagnostic logging, and corpus-level reporting.

The families are named with four digits in the source project, so the requested
“family 001–005” range appears here as `family_0001`–`family_0005`.

## What is included

- `episode_specs/`: the human-authored source of truth for five dialogues, including
  scenario cards, memory graphs, session plans, dialogue drafts, and lifecycle gold.
- `src/memory_dataset/`: generic construction, annotation derivation and validation,
  release packaging, online runner, scoring, provider adapters, and report generation.
- `review_packages/`: reproducible construction outputs for inspecting every annotation.
- `release_packages/`: runtime-visible episodes plus hidden evaluator gold.
- `specs/` and `schemas/`: runtime contracts, policies, and construction schemas.
- `scripts/`: schema export, annotated transcript rendering, and slot-loss analysis.
- `tests/`: focused regression coverage for construction, annotation, release, and eval.
- `docs/`: the current method, annotation model, architecture, and evaluation protocol in
  English. Historical project-management and review discussions are intentionally absent.

The five complete upstream Mem-Gallery JSON files are not copied into this repository.
The generated review packages do contain normalised excerpts from the selected source
sessions so provenance can be audited. The local corpus snapshot did not include its
referenced license file, so resolve redistribution terms before publishing this repository;
use a private remote in the meantime. Rebuilding from seed requires an external checkout.

## Installation

Python 3.11 is recommended. The original project uses a Conda environment.

```bash
conda create -y -n memory-lifecycle python=3.11
conda activate memory-lifecycle
pip install -e '.[dev]'
pytest
python scripts/check_english.py
```

Optional live adapters are installed explicitly:

```bash
pip install -e '.[openai]'
pip install -e '.[gemini]'
pip install -e '.[mem0]'
```

Never commit `.env`; use `.env.example` as a local template.

## Rebuild from the external source corpus

The expected external layout is `SOURCE_ROOT/data/dialog/*.json`.

```bash
memory-dataset build-all \
  --spec-root episode_specs \
  --source-root /path/to/Mem-Gallery \
  --output-root review_packages_rebuilt

memory-dataset package \
  --review-root review_packages_rebuilt \
  --output-root release_packages_rebuilt
```

Build output is deterministic and contains no timestamps, absolute paths, or hostnames.
The five required upstream files are listed in [DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).
Set `MEM_GALLERY_ROOT` to that checkout when running the construction integration tests;
those tests skip cleanly when the external corpus is unavailable.

## Inspect annotations

```bash
python scripts/render_transcript.py review_packages/family_0001 \
  --output /tmp/family_0001_annotated.md
```

The rendered transcript joins dialogue turns with selective-write labels, memory deltas,
state snapshots, clarification checkpoints, and counterfactual expectations.

## Run evaluation and produce a report

Calibrate one family with four deterministic behaviours:

```bash
memory-dataset probe \
  --release release_packages/family_0001 \
  --limits specs/runtime_limits.yaml \
  --output results/probe_0001.json \
  --log-dir logs
```

Generate a five-family JSON summary and English Markdown report:

```bash
memory-dataset report \
  --release-root release_packages \
  --output reports/baseline_report.md \
  --json-output reports/baseline_report.json \
  --log-dir -
```

Evaluate a conforming external agent:

```bash
memory-dataset evaluate \
  --agent your_package.your_module:YourAgent \
  --release release_packages/family_0001 \
  --actor-id your-registered-actor-id \
  --output results/your_agent_family_0001.json
```

An agent implements `reset()` and `observe(context, memory_api)` and returns the object
defined by `specs/agent_output.schema.json`. Use a fresh agent instance for every full
episode and counterfactual variant; the evaluator enforces this for imported classes.

## Important status and publication warning

All five families have `review_status: pending_human_review`. They have deterministic
schema, semantic, replay, leakage, and oracle checks, but have not completed independent
dual human review. Treat them as research-pilot annotations, not approved final gold.

The tracked `release_packages/*/hidden/` directories contain scoring answers. This makes
the repository convenient for development and reproducibility but unsuitable as a blind
public leaderboard package. For a public benchmark, publish only `public/` and operate the
hidden evaluator privately. Anyone who reads hidden gold must not be evaluated on it.

No license is asserted in this extracted directory because the source project's code and
the local upstream data snapshot did not provide sufficient licensing evidence. The
review packages include selected source excerpts. Resolve licensing before making the
remote repository public.
