"""Recompute validation evidence and register eligible immutable transfer versions."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))


def main():
    import torch
    from safetensors.torch import load_file
    from vista_ml.data import checksum, load_manifest
    from vista_ml.inference import TrainedDetector
    from vista_ml.transfer import selected_threshold

    torch.set_num_threads(2)
    root = ROOT / "artifacts"
    registry = root / "registry.json"
    entries = json.loads(registry.read_text())
    expected = {
        r["video_id"]: r
        for r in load_manifest(ROOT / "data/rwf-manifest.csv")
        if r["split"] == "validation"
    }
    accepted = []
    for architecture in ["cnn_lstm", "r3d_18"]:
        folder = root / f"rwf-{architecture}-transfer-candidate"
        if not (folder / "metadata.json").exists():
            continue
        metadata = json.loads((folder / "metadata.json").read_text())
        entry = json.loads((folder / "candidate-entry.json").read_text())
        predictions = json.loads((folder / "validation.json").read_text())
        assert len(predictions) == len(expected) == 299
        assert {p["video_id"] for p in predictions} == set(expected)
        assert all(
            p["split"] == "validation"
            and str(p["label"]) == expected[p["video_id"]]["label"]
            for p in predictions
        )
        measured = selected_threshold(
            [p["label"] for p in predictions], [p["score"] for p in predictions]
        )
        assert measured == metadata["validation_metrics"] == entry["validation_metrics"]
        assert entry["metrics"] is None and entry["validation_candidate"] is True
        assert metadata["test_evaluated"] is False
        assert metadata["manifest_sha256"] == checksum(ROOT / "data/rwf-manifest.csv")
        assert metadata["protocol_sha256"] == checksum(
            ROOT / "docs/transfer-experiment-protocol.md"
        )
        assert (
            entry["sha256"]
            == metadata["artifact_sha256"]
            == checksum(root / entry["artifact"])
        )
        pretrained = (
            root / "pretrained" / metadata["pretrained_source"].rsplit("/", 1)[1]
        )
        assert metadata["pretrained_sha256"] == checksum(pretrained)
        original = torch.load(pretrained, weights_only=True, map_location="cpu")
        actual = load_file(str(root / entry["artifact"]))
        for name, tensor in original.items():
            if architecture == "cnn_lstm" and name.startswith("features."):
                assert torch.equal(tensor, actual[name]), name
            elif architecture == "r3d_18" and not name.startswith("fc."):
                assert torch.equal(tensor, actual["backbone." + name]), name
        detector = TrainedDetector(entry, root)
        detector.load()
        eligibility = (
            measured["balanced_accuracy"]
            >= metadata["baseline_validation_balanced_accuracy"] + 0.02
        )
        if not eligibility:
            print(
                json.dumps(
                    dict(
                        model=architecture,
                        registered=False,
                        reason="Insufficient validation improvement",
                        metrics=measured,
                    )
                )
            )
            continue
        previous = next(
            (
                e
                for e in entries
                if (e["model_id"], e["version"])
                == (entry["model_id"], entry["version"])
            ),
            None,
        )
        if previous is not None:
            assert previous == entry, "Existing immutable version differs"
        else:
            entries.append(entry)
        metadata.update(
            validation_candidate=True,
            sample_fps=entry["sample_fps"],
            frozen_backbone_verified=True,
            current_invocation_wall_seconds=metadata["total_wall_seconds"],
            wall_time_scope="Current invocation only; previously extracted feature caches may be reused. Prior invocations and pretrained downloads are excluded.",
        )
        (folder / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        accepted.append(
            dict(
                model=architecture,
                validation_metrics=measured,
                scratch_validation_balanced_accuracy=metadata[
                    "baseline_validation_balanced_accuracy"
                ],
            )
        )
    if accepted:
        temporary = registry.with_suffix(".tmp")
        temporary.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        temporary.replace(registry)
    report = dict(
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        accepted=accepted,
        scope="Internal validation only; no new blind test; frozen pretrained tensors verified identical",
    )
    (root / "transfer-acceptance.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
