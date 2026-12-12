"""Frozen-model exploratory test reuse; never optimize against these scores."""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from vista_ml.data import checksum, load_manifest  # noqa: E402
from vista_ml.evaluate import metrics  # noqa: E402
from vista_ml.inference import TrainedDetector, read_registry  # noqa: E402
from vista_ml.transfer import load_rgb, write  # noqa: E402
from run_rwf_experiment import group_intervals  # noqa: E402


def main():
    import torch

    torch.set_num_threads(2)
    artifacts = ROOT / "artifacts"
    output = artifacts / "reports/transfer-test-exploratory"
    manifest = ROOT / "data/rwf-manifest.csv"
    protocol = ROOT / "docs/transfer-evaluation-protocol.md"
    manifest_hash = checksum(manifest)
    if (
        manifest_hash
        != "b00f9de0383c1fff35cba8991df538a4617876b1d7c287d188d36afb9864298b"
    ):
        raise ValueError("Unexpected manifest")
    entries = [
        e
        for e in read_registry(artifacts / "registry.json")
        if e["version"] == "rwf-transfer-validation-v1"
        and e["model_id"] in {"cnn_lstm", "r3d_18"}
    ]
    if {e["model_id"]: e["threshold"] for e in entries} != {
        "cnn_lstm": 0.44,
        "r3d_18": 0.41,
    }:
        raise ValueError("Frozen models or thresholds changed")
    selection = dict(
        entries=entries,
        manifest_sha256=manifest_hash,
        protocol_sha256=checksum(protocol),
        scope="Exploratory reuse of previously evaluated RWF test; not independent confirmation",
    )
    frozen = output / "frozen-selection.json"
    if frozen.exists():
        previous = json.loads(frozen.read_text())
        if any(previous[k] != v for k, v in selection.items()):
            raise ValueError("Frozen protocol or model entries changed")
    else:
        write(
            frozen,
            dict(selection, frozen_at_utc=datetime.now(timezone.utc).isoformat()),
        )
    all_rows = load_manifest(manifest)
    rows = [r for r in all_rows if r["split"] == "test"]
    if len(rows) != 400:
        raise ValueError("Expected exactly 400 test videos")
    for entry in entries:
        folder = output / entry["model_id"]
        final = folder / "test.json"
        if (folder / "metrics.json").exists():
            print(f"{entry['model_id']}: preserving completed evaluation", flush=True)
            continue
        detector = TrainedDetector(entry, artifacts)
        detector.load()
        progress = folder / "progress.json"
        predictions = json.loads(progress.read_text()) if progress.exists() else []
        if len(predictions) > len(rows):
            raise ValueError("Invalid resume length")
        for measured, row in zip(predictions, rows):
            if measured["video_id"] != row["video_id"] or measured["label"] != int(
                row["label"]
            ):
                raise ValueError("Resume coverage mismatch")
        started = time.perf_counter()
        resumed = len(predictions)
        for index, row in enumerate(rows[resumed:], start=resumed + 1):
            rgb = load_rgb(
                ROOT / "data/datasets/rwf2000/RWF-2000" / row["relative_path"],
                entry["frames"],
            )
            prediction = detector.predict(
                SimpleNamespace(frames=rgb, start=0.0, end=1.0)
            )
            predictions.append(
                dict(
                    video_id=row["video_id"],
                    label=int(row["label"]),
                    score=prediction.score,
                    latency_ms=prediction.latency_ms,
                    split="test",
                    model_id=entry["model_id"],
                    version=entry["version"],
                )
            )
            if index % 10 == 0 or index == len(rows):
                write(progress, predictions)
                print(f"{entry['model_id']}: {index}/{len(rows)} scored", flush=True)
        write(final, predictions)
        measured = metrics(
            [r["label"] for r in predictions],
            [r["score"] for r in predictions],
            entry["threshold"],
            [r["latency_ms"] for r in predictions],
        )
        measured["balanced_accuracy"] = (
            measured["recall"] + measured["specificity"]
        ) / 2
        report = dict(
            metrics=measured,
            videos=len(predictions),
            evaluation_split="test",
            scope=selection["scope"],
            manifest_sha256=manifest_hash,
            protocol_sha256=checksum(protocol),
            artifact_sha256=entry["sha256"],
            predictions_sha256=checksum(final),
            evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
            confidence=group_intervals(
                [dict(r, threshold=entry["threshold"]) for r in predictions], all_rows
            ),
            current_invocation_seconds=time.perf_counter() - started,
            current_invocation_videos=len(rows) - resumed,
            timing_scope="Current invocation excluding model load; may resume earlier predictions; not total training time",
        )
        write(folder / "metrics.json", report)
        write(
            folder / "errors.json",
            [
                r
                for r in predictions
                if (r["score"] >= entry["threshold"]) != bool(r["label"])
            ],
        )
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
