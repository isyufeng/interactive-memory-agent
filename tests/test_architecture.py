"""The layering recorded in `docs/ARCHITECTURE.md`, enforced instead of reviewed.

Two constraints matter, and neither shows up as a test failure on its own:

* `eval/` must not reach into the build layer. Evaluation reads `release_packages/` and
  must stay ignorant of how those packages were produced, otherwise the benchmark can
  start depending on construction internals that a published dataset does not carry.
* the annotation layer must not import `build`. Validators must not know where artifacts
  are written; `construction` calls them, never the reverse.

Both hold today. They are cheap to break by accident with one convenient import, and the
breakage is invisible until someone tries to split the package.

Adding a module to `src/memory_dataset/` fails this test until it is placed in `LAYERS`.
That is deliberate: deciding which layer a new module belongs to is the point.
"""

import ast
from pathlib import Path
from typing import Dict, Set, Tuple

SRC = Path(__file__).resolve().parents[1] / "src/memory_dataset"

# Module (relative to the package, no .py) -> layer.
LAYERS: Dict[str, str] = {
    # entry point: wires the layers together, so it may import all of them
    "cli": "entry",
    # build: turns episode_specs into review_packages and release_packages
    "construction": "build",
    "generation": "build",
    "normalization": "build",
    "source_index": "build",
    "writers": "build",
    "release": "build",
    # annot: derives and checks the annotations
    "counterfactual": "annot",
    "retrieval": "annot",
    "position_audit": "annot",
    "validators": "annot",
    "validators.graph": "annot",
    "validators.dialogue": "annot",
    "validators.lifecycle": "annot",
    "validators.variants": "annot",
    "validators.replay": "annot",
    "validators.release": "annot",
    # eval: scores an agent against a released family
    "eval": "eval",
    "eval.memory_api": "eval",
    "eval.runner": "eval",
    "eval.probe": "eval",
    "eval.baselines": "eval",
    "eval.run_log": "eval",
    "eval.slot_alias": "eval",
    "eval.llm_agent": "eval",
    "eval.mem0_agent": "eval",
    "eval.report": "eval",
    # shared: conventions and models, must not depend on any layer
    "vocabulary": "shared",
    "artifacts": "shared",
    "response_match": "shared",
    "models": "shared",
    "io": "shared",
    "pipeline": "shared",
    "": "shared",  # package __init__
}

ALLOWED: Dict[str, Set[str]] = {
    "entry": {"entry", "build", "annot", "eval", "shared"},
    "build": {"build", "annot", "shared"},
    "annot": {"annot", "shared"},
    "eval": {"eval", "shared"},
    "shared": {"shared"},
}


def _module_name(path: Path) -> str:
    relative = path.relative_to(SRC).with_suffix("")
    parts = [p for p in relative.parts if p != "__init__"]
    return ".".join(parts)


def _resolve(module: str, is_package: bool, level: int, target: str) -> str:
    """Resolve a relative import to a module path inside the package.

    For `__init__.py` the module *is* its own package, so `.graph` inside
    `validators/__init__.py` resolves to `validators.graph`, not `graph`.
    """
    parts = module.split(".") if module else []
    package = parts if is_package else parts[:-1]
    base = package[: len(package) - (level - 1)] if level > 1 else package
    return ".".join([*base, target]) if target else ".".join(base)


def _edges() -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for path in sorted(SRC.rglob("*.py")):
        module = _module_name(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                target = _resolve(module, path.name == "__init__.py", node.level, node.module or "")
                if target:
                    out.add((module, target))
    return out


def test_every_module_is_assigned_a_layer():
    """A new module must be placed deliberately, not inherit a layer by accident."""
    modules = {_module_name(p) for p in SRC.rglob("*.py")}
    assert modules <= set(LAYERS), (
        f"unclassified modules: {sorted(modules - set(LAYERS))} — "
        "add them to LAYERS and to docs/ARCHITECTURE.md"
    )


def test_evaluation_does_not_reach_into_the_build_layer():
    """`eval/` scores what is in `release_packages/`; how it got there is not its business."""
    offenders = [
        f"{a} imports {b}"
        for a, b in sorted(_edges())
        if LAYERS.get(a) == "eval" and LAYERS.get(b) in {"build", "annot"}
    ]
    assert not offenders, offenders


def test_annotation_does_not_import_the_build_layer():
    """`construction` calls the validators; a validator must not know where output lands."""
    offenders = [
        f"{a} imports {b}"
        for a, b in sorted(_edges())
        if LAYERS.get(a) == "annot" and LAYERS.get(b) == "build"
    ]
    assert not offenders, offenders


def test_shared_modules_depend_on_nothing_above_them():
    """Otherwise `vocabulary` or `artifacts` could not be imported by every layer."""
    offenders = [
        f"{a} imports {b}"
        for a, b in sorted(_edges())
        if LAYERS.get(a) == "shared" and LAYERS.get(b) != "shared"
    ]
    assert not offenders, offenders


def test_the_full_layer_graph_matches_src_readme():
    """Catches any direction the three targeted tests above do not name."""
    offenders = [
        f"{a} ({LAYERS.get(a)}) imports {b} ({LAYERS.get(b)})"
        for a, b in sorted(_edges())
        if LAYERS.get(b) not in ALLOWED[LAYERS[a]]
    ]
    assert not offenders, offenders


def test_the_constraints_are_not_vacuous():
    """A typo in LAYERS could make every test pass by classifying nothing."""
    edges = _edges()
    assert len(edges) > 20, "import graph looks empty; module resolution is probably broken"
    layers_seen = {LAYERS[a] for a, _ in edges} | {LAYERS[b] for _, b in edges if b in LAYERS}
    assert {"build", "annot", "eval", "shared"} <= layers_seen
