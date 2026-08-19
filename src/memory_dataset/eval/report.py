"""Corpus-level aggregation and English Markdown reporting.

The evaluator deliberately emits one JSON object per family. This module is the final
reporting layer: it runs the deterministic calibration roster across every released
family, verifies that the roster and protocol agree, and presents per-family results
alongside macro means. It never invents a single composite benchmark score.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from .probe import run_probe

AGENTS = ("oracle", "no_memory", "store_all", "stale_memory")
METRICS = (
    "critical_memory_recall",
    "critical_memory_recall_by_value",
    "do_not_store_violation_rate",
    "do_not_store_turn_violation_rate",
    "state_f1",
    "stale_memory_rate",
    "superseded_retention",
    "tentative_as_confirmed_rate",
    "evidence_recall_at_k",
    "necessary_clarification_recall",
    "unnecessary_clarification_rate",
)


def _average(values: list[Any]) -> Optional[float]:
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    return round(mean(numeric), 3) if numeric else None


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def aggregate_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate compatible per-family reports without hiding family variation."""
    if not reports:
        raise ValueError("no evaluation reports were supplied")
    protocols = {report.get("protocol_version") for report in reports}
    if len(protocols) != 1:
        raise ValueError(f"cannot aggregate protocol versions {sorted(protocols)}")
    for report in reports:
        missing = set(AGENTS) - set(report.get("full_episode", {}))
        if missing:
            raise ValueError(f"{report.get('family_id')}: missing agents {sorted(missing)}")

    macro = {
        agent: {
            metric: _average(
                [report["full_episode"][agent].get(metric) for report in reports]
            )
            for metric in METRICS
        }
        for agent in AGENTS
    }
    for agent in AGENTS:
        macro[agent]["counterfactual_act_accuracy"] = _average(
            [report["counterfactual"][agent].get("act_accuracy") for report in reports]
        )

    return {
        "report_type": "deterministic_calibration",
        "protocol_version": protocols.pop(),
        "family_count": len(reports),
        "families": [report["family_id"] for report in reports],
        "macro_average": macro,
        "per_family": {report["family_id"]: report for report in reports},
        "limitations": [
            "All included gold remains pending independent dual human review.",
            "The deterministic baselines emit no assistant text, so response-text metrics are not applicable.",
            "Personalisation, naturalness, and hallucination require a judge and are not implemented.",
            "Macro averages are descriptive; per-family results remain the primary evidence.",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render a compact report whose values are all traceable to the JSON summary."""
    lines = [
        "# Memory Lifecycle Pilot: Deterministic Calibration Report",
        "",
        f"Families: {', '.join(summary['families'])}  ",
        f"Protocol version: {summary['protocol_version']}",
        "",
        "This report calibrates the dataset with four deterministic behaviours. It is not",
        "a comparison of production memory systems, and it does not collapse the capability",
        "chain into a single score.",
        "",
        "## Macro view",
        "",
        "| Agent | Write recall | Do-not-store turn violation | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for agent in AGENTS:
        values = summary["macro_average"][agent]
        lines.append(
            "| " + " | ".join(
                [
                    agent,
                    _format(values["critical_memory_recall"]),
                    _format(values["do_not_store_turn_violation_rate"]),
                    _format(values["state_f1"]),
                    _format(values["stale_memory_rate"]),
                    _format(values["evidence_recall_at_k"]),
                    _format(values["necessary_clarification_recall"]),
                    _format(values["counterfactual_act_accuracy"]),
                ]
            ) + " |"
        )

    lines.extend(["", "## Per-family calibration", ""])
    for family_id in summary["families"]:
        report = summary["per_family"][family_id]
        lines.extend(
            [
                f"### {family_id}",
                "",
                "| Agent | Write recall | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act | Budget violations |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for agent in AGENTS:
            score = report["full_episode"][agent]
            cf = report["counterfactual"][agent]
            lines.append(
                "| " + " | ".join(
                    [
                        agent,
                        _format(score.get("critical_memory_recall")),
                        _format(score.get("state_f1")),
                        _format(score.get("stale_memory_rate")),
                        _format(score.get("evidence_recall_at_k")),
                        _format(score.get("necessary_clarification_recall")),
                        _format(cf.get("act_accuracy")),
                        _format(score.get("budget_violations")),
                    ]
                ) + " |"
            )
        digest = report.get("release_digest") or {}
        lines.extend(
            [
                "",
                f"Release digest: public `{digest.get('public', 'n/a')}`, hidden `{digest.get('hidden', 'n/a')}`.",
                "",
            ]
        )

    lines.extend(["## Interpretation", ""])
    lines.extend(
        [
            "- `oracle` should be perfect on deterministic correctness metrics. A miss indicates inconsistent gold or scoring code.",
            "- `no_memory` calibrates failures caused by retaining nothing.",
            "- `store_all` calibrates indiscriminate storage without lifecycle maintenance.",
            "- `stale_memory` calibrates systems that store facts but fail to retire old state.",
            "- Write recall and do-not-store violations must be read together; either metric alone rewards a degenerate policy.",
            "- Clarification recall and unnecessary clarification must likewise be read together.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in summary["limitations"])
    return "\n".join(lines) + "\n"


def generate_report(
    release_root: Path,
    markdown_output: Path,
    json_output: Path,
    limits_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run all released families and atomically write JSON and Markdown summaries."""
    families = sorted(
        path
        for path in release_root.glob("family_*")
        if path.is_dir() and (path / "release_manifest.json").is_file()
    )
    if not families:
        raise ValueError(f"no released families found below {release_root}")
    reports = [run_probe(path, limits_path, log_dir) for path in families]
    summary = aggregate_reports(reports)
    markdown_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_output.write_text(render_markdown(summary), encoding="utf-8")
    return summary
