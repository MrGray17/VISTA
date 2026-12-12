"""Explicit local registration of trained artifacts with provenance."""

import argparse
import json
import os
from pathlib import Path

from vista_ml.data import checksum
from vista_ml.inference import TrainedDetector, read_registry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--artifact", required=True, help="Relative to trusted root")
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    root = args.root.resolve()
    artifact = (root / args.artifact).resolve()
    if not artifact.is_relative_to(root):
        parser.error("Artifact escapes trusted root")
    entry = dict(
        model_id=args.model_id,
        version=args.version,
        artifact=args.artifact,
        architecture=metadata["architecture"],
        frames=metadata["frames"],
        size=metadata["size"],
        sha256=checksum(artifact),
        training_manifest_sha256=metadata["manifest_sha256"],
        threshold=args.threshold,
        metrics=None,
        hardware=metadata.get("device"),
    )
    for name in [
        "preprocessing",
        "sample_fps",
        "validation_candidate",
        "validation_metrics",
        "limitations",
    ]:
        if name in metadata:
            entry[name] = metadata[name]
    if metadata.get("test_evaluated") is False:
        entry["validation_candidate"] = True
    if args.evaluation:
        report = json.loads(args.evaluation.read_text())
        if report["threshold"] != args.threshold:
            parser.error("Threshold differs from evaluation threshold")
        entry["metrics"] = report
    registry = root / "registry.json"
    entries = read_registry(registry) if registry.exists() else []
    if any(
        (e["model_id"], e["version"]) == (args.model_id, args.version) for e in entries
    ):
        parser.error("Version already registered; use a new immutable version")
    detector = TrainedDetector(entry, root)
    detector.load()
    temporary = registry.with_suffix(".tmp")
    temporary.write_text(json.dumps(entries + [entry], indent=2))
    os.replace(temporary, registry)
    print(
        json.dumps(
            {
                "registered": args.model_id,
                "version": args.version,
                "sha256": entry["sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
