# Construction schemas

These JSON Schemas are generated from the strict Pydantic models in
`src/memory_dataset/artifacts.py`:

- `episode_spec.schema.json`
- `scenario_card.schema.json`
- `memory_graph.schema.json`
- `session_plan.schema.json`
- `dialogue.schema.json`
- `lifecycle_annotations.schema.json`

All models reject extra fields. Regenerate schemas after changing a model:

```bash
python scripts/export_schemas.py
```

Runtime contracts live in `specs/agent_output.schema.json` and
`specs/memory_api.schema.json`; the same script regenerates them.

