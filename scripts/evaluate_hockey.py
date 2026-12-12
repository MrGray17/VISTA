"""Freeze thresholds on validation data, then evaluate held-out Hockey baseline models."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-m", *map(str, args)], cwd=ROOT, check=True)


def main():
    artifacts = ROOT / "artifacts"
    registry = artifacts / "hockey-baseline-registry.json"
    entries = []
    for architecture in ["cnn_lstm", "c3d"]:
        folder = artifacts / (
            "hockey-cnn-lstm-baseline"
            if architecture == "cnn_lstm"
            else "hockey-c3d-baseline"
        )
        metadata = json.loads((folder / "metadata.json").read_text())
        entries.append(
            dict(
                model_id=architecture,
                version="hockey-baseline-v1",
                architecture=architecture,
                artifact=(folder / "best.safetensors")
                .relative_to(artifacts)
                .as_posix(),
                sha256=metadata["artifact_sha256"],
                training_manifest_sha256=metadata["manifest_sha256"],
                frames=metadata["frames"],
                size=metadata["size"],
                threshold=0.5,
                hardware=metadata["device"],
                metrics=None,
                dataset_version="local-hockey-sha256-deduplicated-seed42",
                limitations="Initial low-resolution baseline; source match IDs unavailable; not validated on RWF-2000",
            )
        )
    registry.write_text(json.dumps(entries, indent=2))
    manifest, data = ROOT / "data/hockey-manifest.csv", ROOT / "data/datasets/hockey"
    for entry in entries:
        output = artifacts / "reports" / entry["model_id"]
        output.mkdir(parents=True, exist_ok=True)
        validation, test = output / "validation.json", output / "test.json"
        run(
            "vista_ml.predict",
            registry,
            entry["model_id"],
            entry["version"],
            artifacts,
            manifest,
            data,
            validation,
            "--split",
            "validation",
        )
        run("vista_ml.threshold", validation, output / "threshold.json")
        threshold = json.loads((output / "threshold.json").read_text())["threshold"]
        entry["threshold"] = threshold
        registry.write_text(json.dumps(entries, indent=2))
        run(
            "vista_ml.predict",
            registry,
            entry["model_id"],
            entry["version"],
            artifacts,
            manifest,
            data,
            test,
            "--split",
            "test",
        )
        run(
            "vista_ml.evaluate", test, output / "metrics.json", "--threshold", threshold
        )
        entry["metrics"] = json.loads((output / "metrics.json").read_text())
        folder = artifacts / Path(entry["artifact"]).parent
        run(
            "vista_ml.plots",
            test,
            output,
            "--threshold",
            threshold,
            "--history",
            folder / "history.json",
        )
        registry.write_text(json.dumps(entries, indent=2))
    print(
        json.dumps(
            [{"id": e["model_id"], "metrics": e["metrics"]} for e in entries], indent=2
        )
    )


if __name__ == "__main__":
    main()
