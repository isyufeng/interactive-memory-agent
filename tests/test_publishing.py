import json
import os
from pathlib import Path

import pytest

from memory_dataset.construction import build_all
from memory_dataset.validators.replay import replay_errors

SPECS = Path("episode_specs")
SOURCE = Path(os.environ.get("MEM_GALLERY_ROOT", "../Mem-Gallery"))

pytestmark = pytest.mark.skipif(
    not (SOURCE / "data/dialog").is_dir(),
    reason="integration rebuild requires an external Mem-Gallery checkout",
)


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    root = tmp_path_factory.mktemp("published")
    build_all(SPECS, SOURCE, root)
    return root


def test_build_is_deterministic(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    build_all(SPECS, SOURCE, first)
    build_all(SPECS, SOURCE, second)
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(second) for p in second.rglob("*") if p.is_file())
    for relative in files:
        assert (first / relative).read_bytes() == (second / relative).read_bytes()


def test_stale_output_is_removed(published):
    family = published / "family_0001"
    stale = family / "09_counterfactuals" / "Z.json"
    stale.write_text("{}", encoding="utf-8")
    manifest = family / ".build_manifest.json"
    generated = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps(generated + ["09_counterfactuals/Z.json"]), encoding="utf-8")
    build_all(SPECS, SOURCE, published)
    assert not stale.exists()


def test_human_authored_files_are_preserved(published):
    note = published / "family_0001" / "REVIEWER_NOTE.md"
    note.write_text("kept", encoding="utf-8")
    build_all(SPECS, SOURCE, published)
    assert note.read_text(encoding="utf-8") == "kept"


def test_failed_batch_leaves_output_untouched(tmp_path):
    output = tmp_path / "out"
    build_all(SPECS, SOURCE, output)
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}

    broken = tmp_path / "specs"
    broken.mkdir()
    (broken / "family_0001").symlink_to((SPECS / "family_0001").resolve())
    bad = broken / "family_9999"
    bad.mkdir()
    (bad / "episode.yaml").write_text("spec_version: '1.0'\nfamily_id: family_9999\n", encoding="utf-8")

    with pytest.raises(ValueError):
        build_all(broken, SOURCE, output)
    assert {p: p.read_bytes() for p in output.rglob("*") if p.is_file()} == before
    assert not (output / ".staging").exists()


def test_gold_deltas_replay_into_gold_states(published):
    family = published / "family_0001"
    units = json.loads((family / "03_memory_graph" / "memory_graph.json").read_text())["memory_units"]
    deltas = [json.loads(line) for line in (family / "07_memory_states" / "memory_deltas.jsonl").read_text().splitlines() if line]
    states = [json.loads(line) for line in (family / "07_memory_states" / "gold_states.jsonl").read_text().splitlines() if line]
    assert replay_errors(units, deltas, states) == []


def test_replay_detects_a_dropped_delta(published):
    family = published / "family_0001"
    units = json.loads((family / "03_memory_graph" / "memory_graph.json").read_text())["memory_units"]
    deltas = [json.loads(line) for line in (family / "07_memory_states" / "memory_deltas.jsonl").read_text().splitlines() if line]
    states = [json.loads(line) for line in (family / "07_memory_states" / "gold_states.jsonl").read_text().splitlines() if line]
    assert replay_errors(units, deltas[:-1], states) != []
