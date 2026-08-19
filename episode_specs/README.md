# Episode specifications

Each family directory is the human-authored source of truth. Generated review and release
packages must never be hand-edited; change these files and rebuild.

Required files:

```text
episode.yaml
scenario_card.yaml
memory_graph.json
session_plan.yaml
dialogue_draft.json
steps_6_9.yaml
```

Python code must remain family-agnostic. New content is added through a new directory,
never by adding family IDs, turn IDs, slot names, or dialogue text to `src/`.

The annotation dependency chain is described in `docs/ANNOTATION.md`. The construction
and review expectations are described in `docs/DESIGN.md`.

