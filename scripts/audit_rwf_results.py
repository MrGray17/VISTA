"""Recompute held-out evidence and reject inconsistent provenance; no inference."""

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))


def main():
    from vista_ml.data import checksum, load_manifest
    from vista_ml.evaluate import metrics

    manifest = ROOT / "data/rwf-manifest.csv"
    rows = load_manifest(manifest)
    audit = json.loads((ROOT / "data/rwf-audit.json").read_text())
    assert not audit["errors"] and len(audit["videos"]) == len(rows) == 1988
    assert audit["manifest_sha256"] == checksum(manifest)
    hashes, groups = defaultdict(set), defaultdict(set)
    for video in audit["videos"]:
        hashes[video["sha256"]].add(video["split"])
        groups[video["source_group_id"]].add(video["split"])
    assert all(len(v) == 1 for v in hashes.values())
    assert all(len(v) == 1 for v in groups.values())
    reports = ROOT / "artifacts/reports/rwf"
    frozen_path = reports / "frozen-selection.json"
    frozen = json.loads(frozen_path.read_text())
    assert frozen["manifest_sha256"] == checksum(manifest)
    assert frozen["protocol_sha256"] == checksum(
        ROOT / "docs/rwf-experiment-protocol.md"
    )
    frozen_time = datetime.fromisoformat(frozen["frozen_at_utc"]).timestamp()
    live = json.loads((ROOT / "artifacts/registry.json").read_text())
    summaries = []
    for entry in frozen["models"]:
        folder = reports / entry["model_id"]
        artifact = ROOT / "artifacts" / entry["artifact"]
        assert checksum(artifact) == entry["sha256"]
        registered = next(
            e
            for e in live
            if (e["model_id"], e["version"]) == (entry["model_id"], entry["version"])
        )
        for key in entry:
            if key != "metrics":
                assert entry[key] == registered[key], key
        threshold = json.loads((folder / "threshold.json").read_text())
        assert threshold["threshold"] == entry["threshold"]
        assert threshold["validation_predictions_sha256"] == checksum(
            folder / "validation.json"
        )
        validation = json.loads((folder / "validation.json").read_text())
        test = json.loads((folder / "test.json").read_text())
        for split, predictions in [("validation", validation), ("test", test)]:
            expected = {r["video_id"]: r for r in rows if r["split"] == split}
            assert len(expected) == len(predictions)
            assert {p["video_id"] for p in predictions} == set(expected)
            assert all(
                p["split"] == split
                and str(p["label"]) == expected[p["video_id"]]["label"]
                and p["model_id"] == entry["model_id"]
                and p["version"] == entry["version"]
                for p in predictions
            )
        selected = max(
            (
                metrics(
                    [p["label"] for p in validation],
                    [p["score"] for p in validation],
                    i / 100,
                )
                for i in range(1, 100)
            ),
            key=lambda m: (m["f1"], m["threshold"]),
        )
        assert selected["threshold"] == entry["threshold"]
        assert (folder / "test.json").stat().st_mtime >= frozen_time
        recomputed = metrics(
            [p["label"] for p in test],
            [p["score"] for p in test],
            entry["threshold"],
            [p["latency_ms"] for p in test],
        )
        stored = json.loads((folder / "metrics.json").read_text())
        assert all(stored[k] == value for k, value in recomputed.items())
        assert registered["metrics"] == stored
        failures = json.loads((folder / "errors.json").read_text())
        assert {p["video_id"] for p in failures} == {
            p["video_id"]
            for p in test
            if (p["score"] >= entry["threshold"]) != bool(p["label"])
        }
        metadata = json.loads((artifact.parent / "metadata.json").read_text())
        history = json.loads((artifact.parent / "history.json").read_text())
        best_epoch = min(history, key=lambda h: h["validation_loss"])["epoch"]
        assert metadata["artifact_sha256"] == entry["sha256"]
        assert metadata["manifest_sha256"] == checksum(manifest)
        assert metadata["test_evaluated"] is True
        assert metadata["benchmark_metrics"] == stored
        assert metadata["epochs_completed"] == len(history)
        assert 1 <= len(history) <= 12
        summaries.append(
            dict(
                model=entry["model_id"],
                epochs=len(history),
                best_epoch=best_epoch,
                test_videos=len(test),
                errors=len(failures),
            )
        )
    assert {e["model"] for e in summaries} == {"cnn_lstm", "c3d"}
    print(
        json.dumps(
            dict(
                result="passed",
                scope="artifact/protocol/partition/threshold/metrics/error-ledger consistency; no claim of unseen scene independence",
                models=summaries,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
