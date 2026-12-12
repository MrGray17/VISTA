"""Prevent source/copy leakage and cache corruption from changing experiments."""

import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from vista_ml.dataset import ManifestDataset

spec = importlib.util.spec_from_file_location(
    "prepare_rwf", Path(__file__).resolve().parents[2] / "scripts/prepare_rwf.py"
)
prepare_rwf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_rwf)


def test_duplicate_connected_sources_protect_entire_test_group():
    def row(source, digest, split="train", label="0"):
        return dict(
            video_id=digest,
            source_group_id=source,
            split=split,
            relative_path=f"{split}/{source}/{digest}.avi",
            label=label,
        )

    rows = [
        row("test-source", "same", "val"),
        row("alias", "same"),
        row("alias", "different"),
        row("train-a", "copy"),
        row("train-b", "copy"),
        row("train-a", "a"),
        row("train-b", "b"),
    ]
    kept, exclusions = prepare_rwf.clean_and_split(rows)
    assert len(exclusions) == 3
    assert all(r["source_group_id"] != "alias" for r in kept if r["split"] != "test")
    assert len({r["video_id"] for r in kept}) == len(kept)
    linked = [r for r in kept if r["video_id"] in {"copy", "a", "b"}]
    assert len({r["source_group_id"] for r in linked}) == 1
    assert len({r["split"] for r in linked}) == 1
    assert prepare_rwf.clean_and_split(rows) == (kept, exclusions)
    with pytest.raises(ValueError, match="conflicting labels"):
        prepare_rwf.clean_and_split([row("a", "same"), row("b", "same", label="1")])


def test_frame_cache_matches_uncached_eval_and_rejects_corruption(tmp_path):
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (40, 40))
    assert writer.isOpened()
    for i in range(8):
        writer.write(np.full((40, 40, 3), i * 25, dtype=np.uint8))
    writer.release()
    row = dict(
        video_id="source",
        relative_path=video.name,
        label="0",
        split="validation",
        dataset_source="synthetic-test-only",
        source_group_id="source",
    )
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    cached = ManifestDataset(
        manifest, tmp_path, "validation", 4, 32, tmp_path / "cache"
    )
    plain = ManifestDataset(manifest, tmp_path, "validation", 4, 32)
    first, _ = cached[0]
    assert torch.equal(first, plain[0][0])
    assert torch.equal(first, cached[0][0])
    cache = next((tmp_path / "cache").glob("*.npy"))
    np.save(cache, np.zeros((1,), dtype=np.uint8))
    with pytest.raises(ValueError, match="Invalid frame cache"):
        cached[0]


def test_group_intervals_require_complete_held_out_predictions():
    runner_spec = importlib.util.spec_from_file_location(
        "run_rwf_experiment",
        Path(__file__).resolve().parents[2] / "scripts/run_rwf_experiment.py",
    )
    runner = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    manifest = [
        dict(video_id=str(i), source_group_id=str(i // 2), split="test")
        for i in range(8)
    ]
    predictions = [
        dict(video_id=str(i), label=i % 2, score=float(i % 2), threshold=0.5)
        for i in range(8)
    ]
    result = runner.group_intervals(predictions, manifest)
    assert result["source_groups"] == 4
    assert result["intervals"]["accuracy"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="exact held-out manifest"):
        runner.group_intervals(predictions[:-1], manifest)
    with pytest.raises(ValueError, match="exact held-out manifest"):
        runner.group_intervals(predictions[:-1] + [predictions[0]], manifest)
