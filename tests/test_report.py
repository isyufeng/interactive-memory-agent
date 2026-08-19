import json
from pathlib import Path

from memory_dataset.eval.probe import run_probe
from memory_dataset.eval.report import AGENTS, aggregate_reports, generate_report


def test_report_aggregates_all_five_families(tmp_path):
    summary = generate_report(
        Path("release_packages"),
        tmp_path / "report.md",
        tmp_path / "report.json",
        Path("specs/runtime_limits.yaml"),
        None,
    )
    assert summary["family_count"] == 5
    assert summary["families"] == [f"family_{index:04d}" for index in range(1, 6)]
    assert set(summary["macro_average"]) == set(AGENTS)
    assert summary["macro_average"]["oracle"]["state_f1"] == 1.0
    assert "Deterministic Calibration Report" in (tmp_path / "report.md").read_text()
    assert json.loads((tmp_path / "report.json").read_text())["family_count"] == 5


def test_aggregate_preserves_per_family_reports():
    report = run_probe(Path("release_packages/family_0001"))
    summary = aggregate_reports([report])
    assert summary["per_family"]["family_0001"] == report
