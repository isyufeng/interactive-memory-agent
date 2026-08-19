# Interactive Memory Agent

An interactive, English-language research slice (`family_0001`–`family_0005`) of a
memory-lifecycle benchmark for conversational agents.

## What problem this solves

Most memory-agent evaluation is static: the agent sees a complete transcript and answers a
question about it. This project asks a harder, more realistic question instead. Given only a
bounded, per-session window of context, can an agent decide **at each turn** what is worth
storing, revise that memory as facts change (tentative → confirmed → superseded → retracted),
retrieve the right evidence later, and know when to answer versus ask a clarifying question —
even after the raw conversation history has been forgotten?

## What this repository contains

Five hand-authored dialogues across distinct domains (career planning, family logistics,
dog-behaviour research, academic pet care, sustainable fashion), each covering a different
lifecycle pattern (supersession, confirmation, retraction, expiration). Every dialogue carries
full lifecycle gold — turn-level selective-write labels, memory deltas, state snapshots,
clarification checkpoints, and history-controlled counterfactual variants — plus the complete
pipeline from construction through validation, release packaging, online evaluation, and
reporting. Construction output is deterministic and byte-identical across rebuilds.

## Status

All five families are pilot annotations (`review_status: pending_human_review`). They pass
deterministic schema, semantic, and replay checks, but have not yet completed independent
dual human review.

## Learn more

See [`docs/`](docs/) for repository layout, installation, rebuilding from the source corpus,
running evaluation, and publication/licensing notes.
