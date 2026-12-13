"""Summarize errors by publisher action tags using frozen AIRTLab predictions."""

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGS = {
    0: ("nonviolent", "7840b880f022c60f90842f054a12bc48832967e6", 60),
    1: ("violent", "0cdc44feb9a066b362526f01fdf47ca798f09a02", 115),
}


def read_tags(path, digest, size):
    raw = path.read_bytes()
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if actual != digest:
        raise ValueError(f"Publisher annotation hash mismatch: {path}")
    reader = csv.reader(io.StringIO(raw.decode("utf-8")), delimiter=";")
    next(reader)
    result = {name: set(actions.split(",")) for name, actions in reader}
    if len(result) != size:
        raise ValueError(f"Unexpected annotation count: {path}")
    return result


def main():
    source = ROOT / "artifacts/reports/external-airtlab120"
    local = ROOT / "data/reports"
    with (source / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = {row["video_id"]: row for row in csv.DictReader(stream)}
    tags = {
        label: read_tags(local / f"airtlab-{name}-actions.csv", digest, size)
        for label, (name, digest, size) in TAGS.items()
    }
    results = {}
    for model in ("r3d_18", "cnn_lstm"):
        prediction_path = source / model / "test.json"
        report = json.loads((source / model / "metrics.json").read_text())
        prediction_raw = prediction_path.read_bytes()
        if hashlib.sha256(prediction_raw).hexdigest() != report["predictions_sha256"]:
            raise ValueError("Predictions differ from frozen evaluation")
        predictions = json.loads(prediction_raw)
        if len(predictions) != len(manifest) or {
            p["video_id"] for p in predictions
        } != set(manifest):
            raise ValueError("Prediction IDs differ from manifest")
        counts, errors = Counter(), Counter()
        for prediction in predictions:
            row = manifest[prediction["video_id"]]
            label = int(row["label"])
            if label != prediction["label"]:
                raise ValueError("Prediction label differs from manifest")
            actions = tags[label][Path(row["relative_path"]).name]
            wrong = (prediction["score"] >= report["metrics"]["threshold"]) != bool(
                label
            )
            for action in actions:
                counts[label, action] += 1
                errors[label, action] += int(wrong)
        results[model] = [
            dict(
                label=label,
                action=action,
                clips=counts[label, action],
                errors=errors[label, action],
            )
            for label, action in sorted(counts)
        ]
    (local / "airtlab-action-errors.json").write_text(json.dumps(results, indent=2))
    for model, groups in results.items():
        print(model)
        for row in sorted(groups, key=lambda r: (r["label"], -r["clips"], r["action"])):
            print(
                f"  label {row['label']} {row['action']}: {row['errors']}/{row['clips']} errors"
            )


if __name__ == "__main__":
    main()
