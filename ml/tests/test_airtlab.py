import copy
import hashlib
import importlib.util
from pathlib import Path
import subprocess
from threading import Event

import pytest

from vista_ml import airtlab


@pytest.fixture
def git_inventory(tmp_path):
    source = tmp_path / "git-source"
    (source / "clips").mkdir(parents=True)
    (source / "clips/one.mp4").write_bytes(b"synthetic integrity fixture, not a video")
    (source / "readme.txt").write_text("fixture")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    digest = subprocess.check_output(
        ["git", "-C", str(source), "write-tree"], text=True
    ).strip()
    output = subprocess.check_output(
        ["git", "-C", str(source), "ls-tree", "-r", "-t", "-z", digest]
    )
    entries = []
    for record in output.split(b"\0"):
        if not record:
            continue
        header, name = record.decode().split("\t")
        mode, kind, sha = header.split()
        entries.append(dict(path=name, mode=mode, type=kind, sha=sha))
    return dict(tree=entries, truncated=False), digest


@pytest.mark.parametrize("change", ["blob", "missing", "duplicate", "truncated"])
def test_inventory_matches_real_git_and_rejects_changed_metadata(git_inventory, change):
    document, root = git_inventory
    assert "clips/one.mp4" in airtlab.verify_git_inventory(document, root)
    altered = copy.deepcopy(document)
    if change == "blob":
        next(r for r in altered["tree"] if r["path"] == "clips/one.mp4")["sha"] = (
            "0" * 40
        )
    elif change == "missing":
        altered["tree"] = [r for r in altered["tree"] if r["path"] != "clips/one.mp4"]
    elif change == "duplicate":
        altered["tree"].append(altered["tree"][0])
    else:
        altered["truncated"] = True
    with pytest.raises(ValueError):
        airtlab.verify_git_inventory(altered, root)


def test_cohort_rule_is_balanced_single_camera_and_independent_of_inventory_order(
    monkeypatch,
):
    entries = {}
    for label, count in [("non-violent", 60), ("violent", 115)]:
        for camera in ["cam1", "cam2"]:
            for index in range(count):
                path = f"violence-detection-dataset/{label}/{camera}/{index}.mp4"
                entries[path] = dict(
                    path=path,
                    type="blob",
                    sha=hashlib.sha1(path.encode()).hexdigest(),
                    size=10,
                )
    monkeypatch.setattr(airtlab, "verify_git_inventory", lambda _: entries)
    monkeypatch.setattr(airtlab, "COHORT_BYTES", 1200)
    selected = airtlab.select_cohort({})
    assert len(selected) == 120 and all("/cam2/" in r["path"] for r in selected)
    assert sum(r["label"] == 0 for r in selected) == 60
    expected = sorted(
        (e for e in entries.values() if "/violent/cam2/" in e["path"]),
        key=lambda e: (e["sha"], e["path"]),
    )[:60]
    assert {r["git_blob_sha1"] for r in selected if r["label"] == 1} == {
        r["sha"] for r in expected
    }
    entries = dict(reversed(list(entries.items())))
    assert airtlab.select_cohort({}) == selected
    entries.pop(next(iter(entries)))
    with pytest.raises(ValueError, match="source inventory"):
        airtlab.select_cohort({})


@pytest.fixture
def fetcher(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "airtlab_fetch_test", scripts / "fetch_airtlab.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_reuses_verified_files_and_recovers_from_unsupported_resume(
    fetcher, tmp_path, monkeypatch
):
    content = b"synthetic source integrity fixture"
    sha = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    row = dict(path="clips/one.mp4", size=len(content), git_blob_sha1=sha)
    target = tmp_path / row["path"]
    target.parent.mkdir()
    target.write_bytes(content)
    monkeypatch.setattr(
        fetcher,
        "run_transfer",
        lambda *_: pytest.fail("Verified content must not be downloaded again"),
    )
    assert fetcher.download_video("curl", row, tmp_path, Event()) == len(content)
    target.unlink()
    partial = target.with_suffix(".mp4.part")
    partial.write_bytes(content[:4])
    commands = []

    def transfer(command, cancelled):
        commands.append(command)
        if len(commands) == 1:
            assert "--continue-at" in command
            return 33
        assert "--continue-at" not in command
        partial.write_bytes(content)
        return 0

    monkeypatch.setattr(fetcher, "run_transfer", transfer)
    assert fetcher.download_video("curl", row, tmp_path, Event()) == len(content)
    assert target.read_bytes() == content and not partial.exists()
    cancelled = Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        fetcher.download_video("curl", row, tmp_path, cancelled)
    assert target.read_bytes() == content


def test_cancelling_transfer_terminates_its_owned_child(fetcher, monkeypatch):
    class Process:
        stopped = False
        returncode = None

        def poll(self):
            return -15 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            assert self.stopped
            return -15

    process = Process()
    monkeypatch.setattr(fetcher.subprocess, "Popen", lambda _: process)
    cancelled = Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        fetcher.run_transfer(["owned fixture curl"], cancelled)
    assert process.stopped
