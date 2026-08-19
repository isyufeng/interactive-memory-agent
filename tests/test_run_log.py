"""Run logs must explain a score, and must never become build artifacts."""

import json
import shutil
from pathlib import Path

from memory_dataset.eval.probe import release_digest, run_probe

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT / "release_packages/family_0004"


def _runs(log_dir):
    """Directory name is "<stamp>_<family_id>_<agent>"; split on the family id, because
    "no_memory" and "stale_memory" share a final token."""
    return {
        p.name.split("family_0004_", 1)[1]: p
        for p in log_dir.iterdir()
        if p.is_dir()
    }


def test_probe_writes_one_log_directory_per_agent(tmp_path):
    run_probe(FAMILY, log_dir=tmp_path)
    runs = _runs(tmp_path)
    assert set(runs) == {"oracle", "no_memory", "store_all", "stale_memory"}
    for path in runs.values():
        assert (path / "run.json").exists()
        assert (path / "turns.jsonl").exists()
        assert (path / "findings.jsonl").exists()
        assert (path / "provenance.json").exists()


def test_oracle_produces_no_findings(tmp_path):
    """If the oracle has findings, the gold disagrees with itself."""
    run_probe(FAMILY, log_dir=tmp_path)
    oracle = _runs(tmp_path)["oracle"]
    assert json.loads((oracle / "run.json").read_text())["totals"]["findings"] == 0
    assert (oracle / "findings.jsonl").read_text() == ""


def test_findings_explain_the_aggregate(tmp_path):
    """store_all violates do_not_store, and the log must name the offending turns."""
    report = run_probe(FAMILY, log_dir=tmp_path)
    assert report["full_episode"]["store_all"]["do_not_store_violation_rate"] > 0
    findings = [
        json.loads(line)
        for line in (_runs(tmp_path)["store_all"] / "findings.jsonl").read_text().splitlines()
    ]
    offenders = [f for f in findings if f["kind"] == "wrote_must_not_store"]
    assert offenders and all("turn_id" in f and "slot" in f for f in offenders)


def test_rejected_writes_are_recorded_with_their_reason(tmp_path):
    """A budget-exhausted agent looks silent unless the journal is logged."""
    run_probe(FAMILY, log_dir=tmp_path)
    rows = [
        json.loads(line)
        for line in (_runs(tmp_path)["store_all"] / "turns.jsonl").read_text().splitlines()
    ]
    rejected = [r for row in rows for r in row["rejected_operations"]]
    assert rejected, "store_all should exceed the budget on this family"
    assert all("error" in r for r in rejected)


def test_dict_valued_states_are_rendered_not_dropped(tmp_path):
    """Unresolved states are dicts and are exactly what a reviewer needs to see."""
    run_probe(FAMILY, log_dir=tmp_path)
    findings = [
        json.loads(line)
        for line in (_runs(tmp_path)["stale_memory"] / "findings.jsonl").read_text().splitlines()
    ]
    mismatches = [f for f in findings if f["kind"] == "state_mismatch"]
    assert mismatches
    assert all(isinstance(f["expected"], list) for f in mismatches)
    assert any("previous_value" in v for f in mismatches for v in f["expected"])


def test_logging_is_opt_in(tmp_path):
    """No log_dir, no side effects: the scorers stay pure for the test suite."""
    before = set(Path.cwd().iterdir())
    run_probe(FAMILY)
    assert set(Path.cwd().iterdir()) == before


def test_logs_are_gitignored():
    assert "logs/" in (ROOT / ".gitignore").read_text()


def test_the_agents_memory_itself_is_persisted(tmp_path):
    """The store is discarded when the episode ends; without these files the memory
    exists only as the operation sequence that produced it."""
    run_probe(FAMILY, log_dir=tmp_path)
    oracle = _runs(tmp_path)["oracle"]

    records = [json.loads(line) for line in (oracle / "memory.jsonl").read_text().splitlines()]
    assert records, "oracle stores records; the log must contain them"
    assert all({"record_id", "slot", "value", "status"} <= set(r) for r in records)

    snapshots = json.loads((oracle / "snapshots.json").read_text())
    assert snapshots, "one snapshot per gold checkpoint"
    any_bucket = next(iter(snapshots.values()))
    assert {"active", "tentative", "unresolved", "superseded", "retracted"} <= set(any_bucket)


def _edited_copy(tmp_path, relative, mutate):
    """A release identical to family_0004 except for one edited file."""
    target = tmp_path / "release"
    shutil.copytree(FAMILY, target)
    path = target / relative
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload))
    return target


def test_digest_is_recorded_in_both_the_report_and_the_log(tmp_path):
    """Comparing two runs must not require comparing directory mtimes."""
    report = run_probe(FAMILY, log_dir=tmp_path)
    assert report["release_digest"] == release_digest(FAMILY)
    logged = json.loads((_runs(tmp_path)["oracle"] / "run.json").read_text())
    assert logged["release_digest"] == report["release_digest"]


def test_digest_ignores_where_the_package_sits(tmp_path):
    """Otherwise the digest could not be compared across machines or checkouts."""
    moved = tmp_path / "somewhere" / "renamed"
    moved.parent.mkdir()
    shutil.copytree(FAMILY, moved)
    assert release_digest(moved) == release_digest(FAMILY)


def test_a_changed_turn_shows_up_as_a_different_public_digest(tmp_path):
    """The 2026-08-10 contamination: an episode's dialogue changed between runs, so the
    agent was shown different turns and no metric was comparable."""

    def retitle(episode):
        episode["sessions"][0]["turns"][0]["text"] += " (edited)"

    edited = _edited_copy(tmp_path, "public/episode.json", retitle)
    assert release_digest(edited)["public"] != release_digest(FAMILY)["public"]
    assert release_digest(edited)["hidden"] == release_digest(FAMILY)["hidden"]


def test_a_changed_gold_shows_up_as_a_different_hidden_digest(tmp_path):
    """Gold-only edits leave behaviour comparable but scores not, so the two sections are
    digested separately rather than as one package-wide hash."""

    def retarget(graph):
        graph["memory_units"][0]["value"] = "edited"

    edited = _edited_copy(tmp_path, "hidden/base/memory_units.json", retarget)
    assert release_digest(edited)["hidden"] != release_digest(FAMILY)["hidden"]
    assert release_digest(edited)["public"] == release_digest(FAMILY)["public"]


def test_written_values_are_logged_not_only_slot_names(tmp_path):
    """"Wrote to dog.name" cannot distinguish the right name from the wrong one."""
    run_probe(FAMILY, log_dir=tmp_path)
    rows = [
        json.loads(line)
        for line in (_runs(tmp_path)["oracle"] / "turns.jsonl").read_text().splitlines()
    ]
    written = [op for row in rows for op in row["operations"] if op["op"] != "NOOP"]
    assert written
    assert any(op.get("value") is not None for op in written)
