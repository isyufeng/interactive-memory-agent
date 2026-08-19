# Repository guidance

- All repository files, documentation, and code comments must be written in English.
- Episode-specific content belongs only in `episode_specs/`, never in Python modules.
- Treat `review_packages/` and `release_packages/` as generated outputs; rebuild rather
  than hand-editing them.
- The external Mem-Gallery corpus is read-only and must not be copied into this repository.
- Preserve deterministic build output: do not write timestamps, hostnames, or absolute
  paths into construction or release artifacts.
- Run tests from the repository root with `pytest`.
- Any actor that reads hidden gold is ineligible for blind evaluation on that family.
- Do not present the annotations as final approved gold until independent dual review is
  complete.

