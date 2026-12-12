import csv
import cv2

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from vista_ml.data import FIELDS, audit, load_manifest, partition, safe_path
from vista_ml.dataset import prepare_frames
from vista_ml.evaluate import metrics
from vista_ml.models import build_model, seed_everything
from vista_ml.inference import TrainedDetector
from vista_ml.data import checksum
from types import SimpleNamespace
from vista_ml.explore import render


@pytest.mark.parametrize("architecture", ["cnn_lstm", "c3d", "r3d_18"])
def test_real_forward_backward_checkpoint(architecture, tmp_path):
    torch.set_num_threads(2)
    seed_everything()
    model = build_model(architecture)
    x = torch.rand(2, 4, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (2,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.tensor([0.0, 1.0])
    )
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.step()
    model.eval()
    path = tmp_path / "smoke.safetensors"
    save_file(model.state_dict(), str(path))
    restored = build_model(architecture).eval()
    restored.load_state_dict(load_file(str(path)))
    with torch.inference_mode():
        assert torch.allclose(model(x), restored(x))
    entry = dict(
        model_id=architecture,
        version="test-only",
        architecture=architecture,
        artifact=path.name,
        sha256=checksum(path),
        training_manifest_sha256="test-fixture",
        frames=4,
        size=32,
        threshold=0.5,
    )
    if architecture == "r3d_18":
        entry.update(size=112, preprocessing="r3d18_kinetics400_v1")
    detector = TrainedDetector(entry, tmp_path)
    detector.load()
    clip = SimpleNamespace(
        frames=np.zeros((4, 32, 32, 3), dtype=np.uint8), start=0.0, end=2.0
    )
    prediction = detector.predict(clip)
    assert 0 <= prediction.score <= 1 and prediction.latency_ms >= 0
    assert detector.health()["available"]
    entry["sha256"] = "invalid"
    assert not detector.health()["available"]


def test_manifest_and_group_split(tmp_path):
    rows = [
        dict(
            video_id=str(i),
            relative_path=f"{i}.mp4",
            label=str(i % 2),
            dataset_source="test",
            split="unassigned",
            source_group_id=str(i // 2),
        )
        for i in range(20)
    ]
    assert partition(rows) == partition(rows)
    splits = partition(rows)
    for i in range(0, 20, 2):
        assert splits[i]["split"] == splits[i + 1]["split"]
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(FIELDS))
        writer.writeheader()
        writer.writerows(splits)
    assert len(load_manifest(path)) == 20
    with pytest.raises(ValueError):
        safe_path(tmp_path, "../escape.mp4")
    assert len(audit(tmp_path, splits)["errors"]) == 20


def test_metrics_and_temporal_transform():
    result = metrics([0, 0, 1, 1], [0.1, 0.9, 0.8, 0.9])
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["false_positive_rate"] == 0.5
    with pytest.raises(ValueError):
        metrics([1], [float("nan")])
    frame = np.full((40, 40, 3), 100, dtype=np.uint8)
    tensor = prepare_frames([frame] * 4, 32, augment=True)
    assert tensor.shape == (4, 3, 32, 32)
    assert torch.equal(tensor[0], tensor[3])


def test_decode_audit_and_actual_chart(tmp_path):
    video = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 32))
    assert writer.isOpened()
    for value in range(8):
        writer.write(np.full((32, 32, 3), value * 20, dtype=np.uint8))
    writer.release()
    row = dict(
        video_id="fixture",
        relative_path="fixture.mp4",
        label="0",
        dataset_source="generated-test-only",
        split="train",
        source_group_id="fixture",
    )
    report = audit(tmp_path, [row])
    assert report["errors"] == []
    assert report["videos"][0]["frames"] == 8
    render(report, tmp_path / "report")
    assert (tmp_path / "report/dataset-analysis.png").stat().st_size > 1000
    leaked = dict(row, video_id="duplicate", split="test")
    assert (
        audit(tmp_path, [row, leaked])["errors"][0]["error"]
        == "Exact duplicate leaks across splits"
    )


@pytest.mark.parametrize("architecture", ["cnn_lstm", "c3d"])
def test_training_loop_on_generated_fixture(architecture, tmp_path, monkeypatch):
    from vista_ml.train import main
    import json

    torch.set_num_threads(2)
    rows = []
    for index in range(4):
        path = tmp_path / f"{index}.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (32, 32)
        )
        assert writer.isOpened()
        for frame in range(8):
            writer.write(np.full((32, 32, 3), index * 40 + frame, dtype=np.uint8))
        writer.release()
        rows.append(
            dict(
                video_id=str(index),
                relative_path=path.name,
                label=str(index % 2),
                dataset_source="generated-smoke-only",
                source_group_id=str(index),
                split="train" if index < 2 else "validation",
            )
        )
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "output"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            architecture,
            str(manifest),
            str(tmp_path),
            str(output),
            "--epochs",
            "1",
            "--frames",
            "4",
            "--size",
            "32",
            "--freeze-epochs",
            "0",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    main()
    assert (output / "best.safetensors").is_file()
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["benchmark_metrics"] is None
    assert len(json.loads((output / "history.json").read_text())) == 1
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            architecture,
            str(manifest),
            str(tmp_path),
            str(output),
            "--epochs",
            "2",
            "--frames",
            "4",
            "--size",
            "32",
            "--freeze-epochs",
            "0",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--audit-report",
            str(output / "data-audit.json"),
            "--resume",
            str(output / "last.pt"),
        ],
    )
    main()
    assert len(json.loads((output / "history.json").read_text())) == 2
    # An apparently valid resume with a different temporal input must fail.
    import sys

    resumed_args = list(sys.argv)
    uninterrupted = tmp_path / "uninterrupted"
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            architecture,
            str(manifest),
            str(tmp_path),
            str(uninterrupted),
            "--epochs",
            "2",
            "--frames",
            "4",
            "--size",
            "32",
            "--freeze-epochs",
            "0",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--audit-report",
            str(output / "data-audit.json"),
        ],
    )
    main()
    resumed = torch.load(output / "last.pt", weights_only=True)
    continuous = torch.load(uninterrupted / "last.pt", weights_only=True)
    assert resumed["history"] == continuous["history"]
    assert all(
        torch.equal(value, continuous["model"][key])
        for key, value in resumed["model"].items()
    )
    monkeypatch.setattr("sys.argv", resumed_args)
    sys.argv[sys.argv.index("--frames") + 1] = "8"
    with pytest.raises(ValueError, match="Resume configuration differs"):
        main()
