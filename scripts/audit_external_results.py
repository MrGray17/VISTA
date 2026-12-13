"""Recompute completed external evidence without inference or model selection."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from vista_ml.data import checksum, load_manifest  # noqa: E402
from vista_ml.evaluate import metrics  # noqa: E402
from run_rwf_experiment import group_intervals  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=["airtlab120", "scfd", "movies", "violentflows"]
    )
    args = parser.parse_args()
    folder = ROOT / f"artifacts/reports/external-{args.dataset}"
    frozen = json.loads((folder / "frozen-selection.json").read_text())
    protocol = (
        ROOT
        / "docs"
        / (
            "airtlab-external-protocol.md"
            if args.dataset == "airtlab120"
            else "external-evaluation-protocol.md"
        )
    )
    assert checksum(protocol) == frozen["protocol_sha256"], "Protocol changed"
    for path, digest in frozen.get("reference_audits_sha256", {}).items():
        assert checksum(ROOT / path) == digest, f"Reference audit changed: {path}"
    if args.dataset == "airtlab120":
        assert (
            checksum(ROOT / "data/airtlab-source-tree.json")
            == frozen["source_inventory_sha256"]
        )
    audit = json.loads((folder / "data-audit.json").read_text())
    manifest_path = folder / "manifest.csv"
    manifest = load_manifest(manifest_path)
    expected = {r["video_id"]: r for r in manifest}
    assert len(expected) == len(manifest) == audit["eligible_videos"]
    assert audit["raw_videos"] == len(audit["videos"]) + len(audit["exclusions"])
    assert Counter(r["label"] for r in manifest) == audit["eligible_class_counts"]
    excluded = {r["relative_path"] for r in audit["exclusions"]}
    eligible = {
        r["relative_path"]: r
        for r in audit["videos"]
        if r["relative_path"] not in excluded
    }
    assert {r["relative_path"] for r in manifest} == set(eligible)
    assert all(
        r["video_id"] == eligible[r["relative_path"]]["video_id"]
        and r["label"] == str(eligible[r["relative_path"]]["label"])
        and r["source_group_id"] == eligible[r["relative_path"]]["source_group_id"]
        for r in manifest
    )
    registry = json.loads((ROOT / "artifacts/registry.json").read_text())
    summaries = []
    for entry in frozen["entries"]:
        registered = next(
            e
            for e in registry
            if (e["model_id"], e["version"]) == (entry["model_id"], entry["version"])
        )
        assert registered == entry, "Registered model selection changed"
        assert checksum(ROOT / "artifacts" / entry["artifact"]) == entry["sha256"]
        model = folder / entry["model_id"]
        report = json.loads((model / "metrics.json").read_text())
        predictions = json.loads((model / "test.json").read_text())
        assert len(predictions) == len(expected)
        assert {p["video_id"] for p in predictions} == set(expected)
        assert all(
            p["split"] == "test" and str(p["label"]) == expected[p["video_id"]]["label"]
            for p in predictions
        )
        assert datetime.fromisoformat(
            report["evaluated_at_utc"]
        ) > datetime.fromisoformat(frozen["frozen_at_utc"])
        for key, digest in {
            "artifact_sha256": entry["sha256"],
            "protocol_sha256": checksum(protocol),
            "manifest_sha256": checksum(manifest_path),
            "predictions_sha256": checksum(model / "test.json"),
        }.items():
            assert report[key] == digest, key
        actual = metrics(
            [p["label"] for p in predictions],
            [p["score"] for p in predictions],
            entry["threshold"],
        )
        actual["balanced_accuracy"] = (actual["recall"] + actual["specificity"]) / 2
        assert report["metrics"] == actual, "Metrics mismatch"
        assert report["confidence"] == group_intervals(
            [dict(p, threshold=entry["threshold"]) for p in predictions], manifest
        )
        assert report["videos"] == len(manifest)
        if args.dataset == "movies":
            admission_path = folder / "source-admission.json"
            admission = json.loads(admission_path.read_text())
            assert report["source_admission_sha256"] == checksum(admission_path)
            assert admission["frozen_selection_sha256"] == checksum(
                folder / "frozen-selection.json"
            )
            assert admission["archive_sha256"] == frozen["archive_sha256"]
            assert admission["addendum_sha256"] == checksum(
                ROOT / "docs/movies-source-audit-addendum.md"
            )
            assert datetime.fromisoformat(
                admission["admitted_at_utc"]
            ) < datetime.fromisoformat(report["evaluated_at_utc"])
        if args.dataset == "airtlab120":
            for key in ["source_inventory_sha256", "reference_audits_sha256"]:
                assert report[key] == frozen[key], key
            assert report["source_corpus_videos"] == 350
        summaries.append(
            dict(model=entry["model_id"], videos=len(predictions), metrics=actual)
        )
    assert {m["model"] for m in summaries} == {"cnn_lstm", "r3d_18"}
    print(
        json.dumps(
            dict(result="passed", dataset=args.dataset, models=summaries), indent=2
        )
    )


if __name__ == "__main__":
    main()
