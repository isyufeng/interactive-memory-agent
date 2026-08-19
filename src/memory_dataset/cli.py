"""Command-line entry points for construction, packaging, evaluation, and reporting."""

import json
from pathlib import Path

import typer

from .construction import build_all, build_episode
from .eval.probe import evaluate_agent, run_probe
from .eval.report import generate_report
from .position_audit import audit_position_diversity, load_dataset_policy
from .release import package_release
from .writers import load_yaml

app = typer.Typer(no_args_is_help=True)


@app.command("build-episode")
def build_episode_command(
    spec: Path = typer.Option(..., help="Path to an episode.yaml construction spec."),
    source_root: Path = typer.Option(..., help="Path to the external Mem-Gallery root."),
    output_root: Path = typer.Option(Path("review_packages"), help="Review-package output."),
) -> None:
    """Build and validate one configuration-driven episode."""
    paths = build_episode(spec, source_root, output_root)
    typer.echo(f"Built {len(paths)} artifacts for {spec}")


@app.command("build-all")
def build_all_command(
    spec_root: Path = typer.Option(Path("episode_specs"), help="Directory of family specs."),
    source_root: Path = typer.Option(..., help="Path to the external Mem-Gallery root."),
    output_root: Path = typer.Option(Path("review_packages"), help="Review-package output."),
) -> None:
    """Build every family found below the spec root."""
    results = build_all(spec_root, source_root, output_root)
    typer.echo(f"Built {len(results)} episode families")
    for family_id, paths in results.items():
        typer.echo(f"- {family_id}: {len(paths)} artifacts")


@app.command("package")
def package_command(
    review_root: Path = typer.Option(Path("review_packages"), help="Built review packages."),
    output_root: Path = typer.Option(Path("release_packages"), help="Release output root."),
) -> None:
    """Split runtime-visible episodes from hidden scoring gold."""
    results = package_release(review_root, output_root)
    typer.echo(f"Packaged {len(results)} episode families")
    for family_id, paths in results.items():
        typer.echo(f"- {family_id}: {len(paths)} files")


@app.command("audit-positions")
def audit_positions_command(
    spec: Path = typer.Option(..., help="Path to an episode.yaml construction spec."),
    policy: Path = typer.Option(
        Path("specs/dataset_construction_policy.yaml"), help="Construction policy."
    ),
    output: Path = typer.Option(None, help="Write JSON here instead of standard output."),
) -> None:
    """Audit operation positions without rebuilding an episode."""
    episode = load_yaml(spec)
    spec_dir = spec.parent
    artifacts = episode["artifacts"]
    dialogue = json.loads((spec_dir / episode["dialogue_generation"]["draft_file"]).read_text())
    graph = json.loads((spec_dir / artifacts["memory_graph"]).read_text())
    annotations = load_yaml(spec_dir / artifacts["lifecycle_annotations"])
    report = audit_position_diversity(
        episode["family_id"], dialogue, graph, annotations, load_dataset_policy(policy)
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if output:
        output.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote {output}")
    else:
        typer.echo(rendered, nl=False)
    if report["enforced"] and not report["passed"]:
        raise typer.Exit(code=1)


@app.command("probe")
def probe_command(
    release: Path = typer.Option(..., help="A packaged family directory."),
    output: Path = typer.Option(None, help="Write the JSON report here."),
    limits: Path = typer.Option(Path("specs/runtime_limits.yaml"), help="Runtime limits."),
    log_dir: Path = typer.Option(Path("logs"), help="Diagnostic logs; '-' disables them."),
) -> None:
    """Run four deterministic calibration baselines on one released family."""
    report = run_probe(release, limits, None if str(log_dir) == "-" else log_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote {output}")
    else:
        typer.echo(rendered, nl=False)


@app.command("evaluate")
def evaluate_command(
    agent: str = typer.Option(..., help="System under test as 'module:ClassName'."),
    release: Path = typer.Option(..., help="A packaged family directory."),
    actor_id: str = typer.Option(None, help="Actor identity for the gold-exposure check."),
    output: Path = typer.Option(None, help="Write the JSON report here."),
    limits: Path = typer.Option(Path("specs/runtime_limits.yaml"), help="Runtime limits."),
    log_dir: Path = typer.Option(Path("logs"), help="Diagnostic logs; '-' disables them."),
) -> None:
    """Score one real agent against one released family."""
    try:
        report = evaluate_agent(
            release, agent, limits, actor_id, None if str(log_dir) == "-" else log_dir
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not report["system_under_test"]["eligibility_checked"]:
        typer.echo(
            "Warning: no --actor-id was supplied, so the gold-exposure check was skipped.",
            err=True,
        )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote {output}")
    else:
        typer.echo(rendered, nl=False)


@app.command("report")
def report_command(
    release_root: Path = typer.Option(
        Path("release_packages"), help="Root containing released family directories."
    ),
    output: Path = typer.Option(Path("reports/baseline_report.md"), help="Markdown output."),
    json_output: Path = typer.Option(
        Path("reports/baseline_report.json"), help="Machine-readable output."
    ),
    limits: Path = typer.Option(Path("specs/runtime_limits.yaml"), help="Runtime limits."),
    log_dir: Path = typer.Option(Path("logs"), help="Diagnostic logs; '-' disables them."),
) -> None:
    """Evaluate all released families and write a corpus-level English report."""
    summary = generate_report(
        release_root=release_root,
        markdown_output=output,
        json_output=json_output,
        limits_path=limits,
        log_dir=None if str(log_dir) == "-" else log_dir,
    )
    typer.echo(f"Reported {summary['family_count']} families to {output} and {json_output}")


if __name__ == "__main__":
    app()

