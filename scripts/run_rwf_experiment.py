"""Execute the fixed laptop RWF protocol; never tune against held-out scores."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, str(ROOT / "ml"))


def run(*args):
    print("RUN: " + " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, "-m", *map(str, args)], cwd=ROOT, check=True)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def group_intervals(rows, manifest, samples=1000):
    import numpy as np

    by_id = {r["video_id"]: r for r in manifest if r["split"] == "test"}
    if len(rows) != len(by_id) or {r["video_id"] for r in rows} != set(by_id):
        raise ValueError("Predictions do not cover the exact held-out manifest")
    groups = sorted({r["source_group_id"] for r in by_id.values()})
    counts = []
    threshold = rows[0]["threshold"]
    for group in groups:
        group_rows = [
            r for r in rows if by_id[r["video_id"]]["source_group_id"] == group
        ]
        counts.append(
            [
                sum(
                    r["label"] == a and (r["score"] >= threshold) == b
                    for r in group_rows
                )
                for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]
            ]
        )
    counts = np.asarray(counts)
    rng = np.random.default_rng(42)
    measured = {k: [] for k in ["accuracy", "f1", "recall", "false_positive_rate"]}
    for _ in range(samples):
        tn, fp, fn, tp = counts[rng.integers(len(groups), size=len(groups))].sum(axis=0)
        measured["accuracy"].append((tn + tp) / (tn + fp + fn + tp))
        measured["f1"].append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
        if tp + fn:
            measured["recall"].append(tp / (tp + fn))
        if tn + fp:
            measured["false_positive_rate"].append(fp / (tn + fp))
    return dict(
        method="Percentile bootstrap of source groups; 95% intervals; 1000 replicates; seed 42",
        source_groups=len(groups),
        intervals={
            k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in measured.items()
        },
    )


def main():
    from vista_ml.data import checksum, load_manifest
    from vista_ml.evaluate import metrics

    artifacts = ROOT / "artifacts"
    manifest = ROOT / "data/rwf-manifest.csv"
    data = ROOT / "data/datasets/rwf2000/RWF-2000"
    audit = ROOT / "data/rwf-audit.json"
    protocol = ROOT / "docs/rwf-experiment-protocol.md"
    registry = artifacts / "rwf-registry.json"
    reports = artifacts / "reports/rwf"
    if (reports / "frozen-selection.json").exists():
        raise ValueError(
            "Selection is already frozen; inspect existing run instead of overwriting final evidence"
        )
    entries = []
    for architecture in ["cnn_lstm", "c3d"]:
        folder = artifacts / f"rwf-{architecture}-baseline"
        if (folder / "metadata.json").exists():
            raise ValueError(
                "Existing experiment output; do not silently overwrite training evidence"
            )
        run(
            "vista_ml.train",
            architecture,
            manifest,
            data,
            folder,
            "--epochs",
            12,
            "--patience",
            4,
            "--batch-size",
            8,
            "--frames",
            8,
            "--size",
            64,
            "--freeze-epochs",
            0,
            "--cache-dir",
            ROOT / "data/cache/rwf-8-64",
            "--audit-report",
            audit,
        )
        metadata = json.loads((folder / "metadata.json").read_text())
        entry = dict(
            model_id=architecture,
            version="rwf-source-group-baseline-v1",
            architecture=architecture,
            artifact=(folder / "best.safetensors").relative_to(artifacts).as_posix(),
            sha256=metadata["artifact_sha256"],
            training_manifest_sha256=metadata["manifest_sha256"],
            frames=8,
            size=64,
            threshold=0.5,
            hardware=metadata["device"],
            metrics=None,
            dataset_version="rwf2000-deduplicated-source-groups-seed42-v1",
            limitations="Compact CPU baseline, 8 frames at 64px, single seed. Source-prefix groups and exact-copy exclusions; near-duplicate camera leakage not ruled out. Video-level metrics; incident boundaries unvalidated.",
        )
        entries.append(entry)
        write(registry, entries)
        output = reports / architecture
        output.mkdir(parents=True, exist_ok=True)
        run(
            "vista_ml.predict",
            registry,
            architecture,
            entry["version"],
            artifacts,
            manifest,
            data,
            output / "validation.json",
            "--split",
            "validation",
        )
        run("vista_ml.threshold", output / "validation.json", output / "threshold.json")
        entry["threshold"] = json.loads((output / "threshold.json").read_text())[
            "threshold"
        ]
        write(registry, entries)
    # Persist BOTH selected artifacts/thresholds before reading either final test.
    write(
        reports / "frozen-selection.json",
        dict(
            frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            protocol_sha256=checksum(protocol),
            manifest_sha256=checksum(manifest),
            models=entries,
        ),
    )
    summaries = []
    rows = load_manifest(manifest)
    for entry in entries:
        output = reports / entry["model_id"]
        run(
            "vista_ml.predict",
            registry,
            entry["model_id"],
            entry["version"],
            artifacts,
            manifest,
            data,
            output / "test.json",
            "--split",
            "test",
        )
        predictions = json.loads((output / "test.json").read_text())
        report = metrics(
            [r["label"] for r in predictions],
            [r["score"] for r in predictions],
            entry["threshold"],
            [r["latency_ms"] for r in predictions],
        )
        confidence = group_intervals(
            [dict(r, threshold=entry["threshold"]) for r in predictions], rows
        )
        report["confidence"] = confidence
        report["evaluation_split"] = "test"
        report["videos"] = len(predictions)
        report["manifest_sha256"] = checksum(manifest)
        write(output / "metrics.json", report)
        failures = [
            dict(
                r,
                relative_path=next(
                    x["relative_path"] for x in rows if x["video_id"] == r["video_id"]
                ),
                error="false_positive" if r["label"] == 0 else "false_negative",
            )
            for r in predictions
            if (r["score"] >= entry["threshold"]) != bool(r["label"])
        ]
        write(output / "errors.json", failures)
        folder = artifacts / Path(entry["artifact"]).parent
        run(
            "vista_ml.plots",
            output / "test.json",
            output,
            "--threshold",
            entry["threshold"],
            "--history",
            folder / "history.json",
        )
        entry["metrics"] = report
        metadata = json.loads((folder / "metadata.json").read_text())
        metadata.update(test_evaluated=True, benchmark_metrics=report)
        write(folder / "metadata.json", metadata)
        summaries.append(
            dict(
                model_id=entry["model_id"],
                metrics=report,
                benchmark=json.loads((output / "test.benchmark.json").read_text()),
            )
        )
        write(registry, entries)
    # Merge only after both final evaluations succeed; keep previous Hockey versions.
    live = artifacts / "registry.json"
    previous = json.loads(live.read_text()) if live.exists() else []
    keys = {(e["model_id"], e["version"]) for e in entries}
    if any((e["model_id"], e["version"]) in keys for e in previous):
        raise ValueError(
            "Version already registered; do not mutate an existing version"
        )
    write(live, previous + entries)
    write(reports / "comparison.json", summaries)
    lines = [
        "# RWF-2000 measured baseline results",
        "",
        "Protocol: [fixed experiment plan](rwf-experiment-protocol.md). Both thresholds were frozen before final test inference.",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | FPR | ROC-AUC | Mean adapter ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summaries:
        m = item["metrics"]
        lines.append(
            f"| {item['model_id']} | "
            + " | ".join(
                f"{m[k]:.4f}"
                for k in [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "false_positive_rate",
                    "roc_auc",
                ]
            )
            + f" | {m['latency_ms']['mean']:.3f} |"
        )
    for item in summaries:
        m, bench = item["metrics"], item["benchmark"]
        lines += [
            "",
            f"## {item['model_id']}",
            "",
            f"Confusion matrix (actual rows, predicted columns): `{m['confusion_matrix']}`.",
            f"Source-group bootstrap 95% intervals: `{json.dumps(m['confidence']['intervals'])}`.",
            f"Artifact bytes: {bench['artifact_bytes']}; parameters: {bench['parameters']}; measured end-to-end videos/s: {bench['end_to_end_videos_per_second']:.3f}.",
            "Raw predictions, errors, curves, thresholds, benchmark scope and hashes are local under `artifacts/reports/rwf/`.",
        ]
    lines += [
        "",
        "## Interpretation limits",
        "",
        "Single training seed; compact 8-frame/64-pixel CPU baselines; filename-derived source grouping cannot exclude all scene/camera leakage. No statistical claim of superiority or deployment suitability. Test results must not guide further selection without a new independent holdout.",
        "Scores are uncalibrated. These video-level labels do not establish incident boundary accuracy. OS-reported peak process memory is recorded in benchmark JSON; GPU/whole-system memory and multi-stream capacity were not measured. Human review remains required.",
    ]
    (ROOT / "docs/rwf-baseline-results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
