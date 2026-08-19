# Data Provenance

The five dialogues are persona-conditioned rewrites derived from selected elements of the
Mem-Gallery corpus. They do not copy exact source dialogue, assistant responses, images, or
question wording. Detailed evidence references and non-reused elements live in each
`episode_specs/<family>/episode.yaml`; unit-level evidence lives in each memory graph.

Reconstruction expects these files under `SOURCE_ROOT/data/dialog/`:

| Family | External source file |
|---|---|
| `family_0001` | `Education_Career_Research_Lifestyle.json` |
| `family_0002` | `Parenting_Commuting_Hobbies_Travel_Gear.json` |
| `family_0003` | `Dog_Behavior_Research_Academic_Life.json` |
| `family_0004` | `Academic_Animal_Pet_Research_Life.json` |
| `family_0005` | `Fashion_Personal_Care_Lifestyle_Shopping.json` |

The complete raw files are not included because the local upstream snapshot did not
contain its referenced license file and at least two contain non-English strings. Do not
copy them into this English-only repository without resolving licensing and language
requirements.

The committed review and release packages are derived artifacts for reproducibility. They
are English-only and allow the annotation and evaluation code to run without the complete
raw corpus. Review packages contain normalised excerpts from the selected source sessions,
so they still require a redistribution decision. Release manifests retain content hashes
and construction references.
