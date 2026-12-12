import importlib.util
import json
from pathlib import Path
import zipfile

import pytest


@pytest.fixture
def external_runner(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "external_source_test", scripts / "evaluate_external.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_admission_is_append_only_and_precedes_scores(
    external_runner, tmp_path, monkeypatch
):
    runner = external_runner
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    document = tmp_path / "docs/movies-source-audit-addendum.md"
    document.write_text("Explicit fixture source admission")
    output = tmp_path / "evaluation"
    output.mkdir()
    frozen = output / "frozen-selection.json"
    frozen.write_text('{"selection": "fixture"}')
    before = frozen.read_bytes()
    digest = runner.admit_movies_source(runner.MOVIES_ARCHIVE_SHA256, frozen, output)
    assert (
        runner.admit_movies_source(runner.MOVIES_ARCHIVE_SHA256, frozen, output)
        == digest
    )
    assert frozen.read_bytes() == before
    record_path = output / "source-admission.json"
    record = json.loads(record_path.read_text())
    assert record["frozen_selection_sha256"] == runner.checksum(frozen)
    with pytest.raises(ValueError, match="Unexpected Movies archive"):
        runner.admit_movies_source("changed archive", frozen, output)
    document.write_text("Changed after source admission")
    with pytest.raises(ValueError, match="admission changed"):
        runner.admit_movies_source(runner.MOVIES_ARCHIVE_SHA256, frozen, output)
    record_path.unlink()
    (output / "cnn_lstm").mkdir()
    (output / "cnn_lstm/metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="after model evaluation"):
        runner.admit_movies_source(runner.MOVIES_ARCHIVE_SHA256, frozen, output)
    assert not record_path.exists()


def test_archive_verification_includes_mpg_and_rejects_modified_content(
    external_runner, tmp_path
):
    root = tmp_path / "source"
    root.mkdir()
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("fights/one.avi", b"fixture positive")
        stream.writestr("noFights/two.mpg", b"fixture negative")
    with zipfile.ZipFile(archive) as stream:
        stream.extractall(root)
    assert external_runner.verify_extracted_movies(root, archive) == 2
    (root / "noFights/two.mpg").write_bytes(b"changed negative")
    with pytest.raises(ValueError, match="Extracted source differs"):
        external_runner.verify_extracted_movies(root, archive)
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../outside.mpg", b"outside")
    with pytest.raises(ValueError, match="escapes dataset root"):
        external_runner.verify_extracted_movies(root, archive)
