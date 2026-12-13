"""Audit and evaluate small external datasets with pre-frozen transfer models."""

import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from vista_ml.data import checksum, load_manifest, safe_path  # noqa: E402
from vista_ml.airtlab import COMMIT as AIRTLAB_COMMIT, select_cohort  # noqa: E402
from vista_ml.evaluate import metrics  # noqa: E402
from vista_ml.inference import TrainedDetector, read_registry  # noqa: E402
from vista_ml.scene_audit import (  # noqa: E402
    fingerprints,
    overlapping_sources,
    video_fingerprints,
    sample_video_frames,
)
from vista_ml.transfer import load_rgb, write  # noqa: E402
from run_rwf_experiment import group_intervals  # noqa: E402

PROFILES = {
    "airtlab120": dict(
        count=120,
        per_class=60,
        source="https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos",
    ),
    "scfd": dict(
        count=300,
        per_class=150,
        source="https://github.com/seymanurakti/fight-detection-surv-dataset",
    ),
    "movies": dict(
        count=201,
        per_class=100,
        class_counts={0: 101, 1: 100},
        source="https://www.kaggle.com/datasets/naveenk903/movies-fight-detection-dataset",
    ),
    "violentflows": dict(
        count=246,
        per_class=123,
        source="https://www.openu.ac.il/home/hassner/data/violentflows/",
    ),
}
LABELS = {
    "fight": 1,
    "fights": 1,
    "violence": 1,
    "violent": 1,
    "nofight": 0,
    "nofights": 0,
    "nonviolence": 0,
    "non-violence": 0,
    "nonviolent": 0,
    "non-violent": 0,
}

MOVIES_ARCHIVE_SHA256 = (
    "d95ed70c19dfcf0e1b94256ad1ab164156f3a5bca6abd7e5133678328185b5fa"
)


def admit_movies_source(archive_sha256, frozen, output):
    if archive_sha256 != MOVIES_ARCHIVE_SHA256:
        raise ValueError(
            "Unexpected Movies archive; source admission requires a separate audit"
        )
    record = dict(
        archive_sha256=archive_sha256,
        frozen_selection_sha256=checksum(frozen),
        addendum_sha256=checksum(ROOT / "docs/movies-source-audit-addendum.md"),
        raw_videos=201,
        raw_class_counts={"0": 101, "1": 100},
    )
    path = output / "source-admission.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if any(previous[k] != v for k, v in record.items()):
            raise ValueError("Movies source admission changed")
    else:
        if any(
            (output / family / "metrics.json").exists()
            for family in ["cnn_lstm", "r3d_18"]
        ):
            raise ValueError("Cannot add source admission after model evaluation")
        write(
            path, dict(record, admitted_at_utc=datetime.now(timezone.utc).isoformat())
        )
    return checksum(path)


def verify_extracted_movies(root, archive):
    count = 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if member.is_dir() or Path(member.filename).suffix.lower() not in {
                ".avi",
                ".mpg",
                ".mp4",
                ".mov",
                ".mpeg",
            }:
                continue
            digest = hashlib.sha256()
            with source.open(member) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            path = safe_path(root, member.filename)
            if (
                not path.is_file()
                or path.stat().st_size != member.file_size
                or checksum(path) != digest.hexdigest()
            ):
                raise ValueError(
                    f"Extracted source differs from archive: {member.filename}"
                )
            count += 1
    return count


def references(include_external=False):
    cache_path = ROOT / "data/cache/scene-fingerprints-v1.json"
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    items = []
    for dataset, folder in [("rwf", "rwf2000/RWF-2000"), ("hockey", "hockey")]:
        audit = json.loads((ROOT / f"data/{dataset}-audit.json").read_text())
        manifest = load_manifest(ROOT / f"data/{dataset}-manifest.csv")
        by_id = {r["video_id"]: r for r in audit["videos"]}
        for row in manifest:
            source = safe_path(ROOT / "data/datasets" / folder, row["relative_path"])
            digest = checksum(source)
            if digest != by_id[row["video_id"]]["sha256"]:
                raise ValueError("Reference footage changed after audit")
            if digest not in cached:
                cached[digest] = video_fingerprints(source).tolist()
            items.append(
                dict(video_id=row["video_id"], sha256=digest, hashes=cached[digest])
            )
            if len(items) % 50 == 0:
                write(cache_path, cached)
                print(f"Reference scenes: {len(items)} audited", flush=True)
    write(cache_path, cached)
    if include_external:
        for dataset, folder in [
            (
                "scfd",
                "fight-detection-surv-dataset-ff83b7c521e5ca4eb67a212cc42dbc54f39d6290",
            ),
            ("movies", "movies"),
        ]:
            audit = json.loads(
                (
                    ROOT / f"artifacts/reports/external-{dataset}/data-audit.json"
                ).read_text()
            )
            rows = audit["videos"] + audit["exclusions"]
            if len(rows) != audit["raw_videos"] or len(
                {r["relative_path"] for r in rows}
            ) != len(rows):
                raise ValueError("Incomplete external reference audit")
            for row in rows:
                source = safe_path(
                    ROOT / "data/datasets" / folder, row["relative_path"]
                )
                if checksum(source) != row["sha256"]:
                    raise ValueError("External reference footage changed after audit")
                items.append(
                    dict(
                        video_id=row["video_id"],
                        sha256=row["sha256"],
                        hashes=row["hashes"],
                    )
                )
    return items


def label_of(path, root):
    labels = {
        LABELS[p.lower()]
        for p in path.relative_to(root).parts[:-1]
        if p.lower() in LABELS
    }
    if len(labels) != 1:
        raise ValueError(
            f"Unknown or ambiguous class directory: {path.relative_to(root)}"
        )
    return labels.pop()


def audit_external(dataset, root, reference, output, cohort=None):
    paths = sorted(
        p
        for p in root.rglob("*")
        if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mpeg", ".mpg"}
    )
    profile = PROFILES[dataset]
    if len(paths) != profile["count"]:
        raise ValueError(f"Expected {profile['count']} videos, found {len(paths)}")
    tree = None
    if dataset == "airtlab120":
        if cohort is None:
            raise ValueError("Pinned AIRTLab inventory is required")
        tree = {r["path"]: dict(sha=r["git_blob_sha1"], size=r["size"]) for r in cohort}
    if dataset == "scfd":
        tree = json.loads((ROOT / "data/scfd-source-tree.json").read_text())
        if tree["sha"] != "ff83b7c521e5ca4eb67a212cc42dbc54f39d6290":
            raise ValueError("Unexpected publisher tree")
        tree = {r["path"]: r for r in tree["tree"] if r["path"].endswith(".mp4")}
    source_hashes = {r["sha256"] for r in reference}
    reference_hashes = np.asarray([r["hashes"] for r in reference], dtype=np.uint64)
    rows, excluded, seen, raw_counts = [], [], {}, Counter()
    for source_index, path in enumerate(paths, 1):
        relative = path.relative_to(root).as_posix()
        label = label_of(path, root)
        raw_counts[label] += 1
        if tree is not None:
            content = path.read_bytes()
            git_hash = hashlib.sha1(
                f"blob {len(content)}\0".encode() + content
            ).hexdigest()
            if (
                relative not in tree
                or tree[relative]["sha"] != git_hash
                or tree[relative]["size"] != len(content)
            ):
                raise ValueError(f"Publisher blob mismatch: {relative}")
        digest = checksum(path)
        # Decode every frame, then separately fingerprint the fixed temporal sample.
        if dataset == "airtlab120":
            sampled, count = sample_video_frames(path, 8, full_decode=True)
            hashes = fingerprints(sampled)
        else:
            capture = cv2.VideoCapture(str(path))
            count = 0
            try:
                expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                while True:
                    ok, _ = capture.read()
                    if not ok:
                        break
                    count += 1
                if count <= 0 or count != expected:
                    raise ValueError(f"Incomplete video decode: {relative}")
            finally:
                capture.release()
            hashes = fingerprints(load_rgb(path, 8))
        matches = overlapping_sources(hashes, reference_hashes)
        reason = None
        if digest in source_hashes:
            reason = "exact prior-dataset duplicate"
        elif digest in seen:
            if seen[digest] != label:
                raise ValueError("Conflicting labels for identical external footage")
            reason = "exact within-dataset duplicate"
        elif matches:
            reason = "possible prior-dataset scene overlap"
        seen[digest] = label
        row = dict(
            video_id=f"{dataset}-{digest[:20]}",
            relative_path=relative,
            label=label,
            sha256=digest,
            split="test",
            dataset_source=dataset,
            frames=count,
            hashes=hashes.tolist(),
        )
        if dataset == "airtlab120":
            row["source_group_id"] = next(
                r["source_group_id"] for r in cohort if r["path"] == relative
            )
        if reason:
            excluded.append(
                dict(
                    row,
                    reason=reason,
                    matched_sources=[reference[i]["video_id"] for i in matches],
                )
            )
        else:
            rows.append(row)
        if dataset == "airtlab120" and source_index % 10 == 0:
            print(
                f"AIRTLab source audit: {source_index}/{len(paths)} fully decoded and fingerprinted",
                flush=True,
            )
    if raw_counts != profile.get(
        "class_counts", {0: profile["per_class"], 1: profile["per_class"]}
    ):
        raise ValueError(f"Unexpected source class counts: {raw_counts}")
    # Connected components give conservative bootstrap units for similar scenes.
    groups = list(range(len(rows)))

    def find(i):
        while groups[i] != i:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i

    hashes = np.asarray([r["hashes"] for r in rows], dtype=np.uint64)
    if len(rows) and dataset != "airtlab120":
        for i, row in enumerate(rows):
            for j in overlapping_sources(
                np.asarray(row["hashes"], dtype=np.uint64), hashes
            ):
                groups[find(j)] = find(i)
        for i, row in enumerate(rows):
            row["source_group_id"] = f"{dataset}-scene-{find(i):04d}"
    audit = dict(
        source=profile["source"],
        raw_videos=len(paths),
        raw_class_counts=dict(raw_counts),
        eligible_videos=len(rows),
        eligible_class_counts=dict(Counter(r["label"] for r in rows)),
        exclusions=excluded,
        videos=rows,
        caveat="Perceptual screening cannot establish full scene/camera or pretraining independence",
    )
    if dataset == "airtlab120":
        audit["source_corpus_videos"] = 350
        audit["grouping"] = (
            "Publisher class/recording identity; cam2 only; shared room and actors remain confounders"
        )
    write(output / "data-audit.json", audit)
    if any(sum(r["label"] == label for r in rows) < 10 for label in [0, 1]):
        raise ValueError("Insufficient eligible external material; see audit")
    fields = [
        "video_id",
        "relative_path",
        "label",
        "dataset_source",
        "split",
        "source_group_id",
    ]
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=PROFILES, nargs="?")
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--archive", type=Path)
    parser.add_argument(
        "--inventory", type=Path, help="Pinned publisher tree for the AIRTLab subset"
    )
    parser.add_argument("--prepare-references", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    if args.prepare_references:
        references()
        return
    if not args.dataset or not args.root:
        parser.error("dataset and root are required")
    is_airtlab = args.dataset == "airtlab120"
    if is_airtlab and (not args.inventory or args.archive):
        parser.error("AIRTLab requires --inventory instead of --archive")
    if not is_airtlab and (not args.archive or args.inventory):
        parser.error("This dataset requires --archive instead of --inventory")
    output = ROOT / f"artifacts/reports/external-{args.dataset}"
    artifacts = ROOT / "artifacts"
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
        raise ValueError("Unexpected frozen entries")
    protocol = ROOT / (
        "docs/airtlab-external-protocol.md"
        if is_airtlab
        else "docs/external-evaluation-protocol.md"
    )
    selection = dict(
        entries=entries,
        dataset=args.dataset,
        source=PROFILES[args.dataset]["source"],
        protocol_sha256=checksum(protocol),
    )
    cohort = None
    if is_airtlab:
        cohort = select_cohort(json.loads(args.inventory.read_text()))
        selection.update(
            publisher_commit=AIRTLAB_COMMIT,
            source_inventory_sha256=checksum(args.inventory),
            reference_audits_sha256={
                p: checksum(ROOT / p)
                for p in [
                    "data/rwf-audit.json",
                    "data/hockey-audit.json",
                    "artifacts/reports/external-scfd/data-audit.json",
                    "artifacts/reports/external-movies/data-audit.json",
                ]
            },
        )
    else:
        selection["archive_sha256"] = checksum(args.archive)
    frozen = output / "frozen-selection.json"
    if frozen.exists():
        previous = json.loads(frozen.read_text())
        if any(previous[k] != v for k, v in selection.items()):
            raise ValueError("Frozen experiment changed")
    else:
        write(
            frozen,
            dict(selection, frozen_at_utc=datetime.now(timezone.utc).isoformat()),
        )
    source_admission_sha256 = None
    if args.dataset == "movies":
        source_admission_sha256 = admit_movies_source(
            selection["archive_sha256"], frozen, output
        )
        if (
            verify_extracted_movies(args.root.resolve(), args.archive)
            != PROFILES["movies"]["count"]
        ):
            raise ValueError("Movies archive inventory mismatch")
    rows = audit_external(
        args.dataset,
        args.root.resolve(),
        references(include_external=is_airtlab),
        output,
        cohort,
    )
    for entry in entries:
        folder = output / entry["model_id"]
        if (folder / "metrics.json").exists():
            print(
                f"Preserving {entry['model_id']} completed external evaluation",
                flush=True,
            )
            continue
        detector = TrainedDetector(entry, artifacts)
        detector.load()
        predictions = []
        for index, row in enumerate(rows, 1):
            source = safe_path(args.root, row["relative_path"])
            rgb = (
                sample_video_frames(source, entry["frames"])[0]
                if is_airtlab
                else load_rgb(source, entry["frames"])
            )
            prediction = detector.predict(
                SimpleNamespace(frames=rgb, start=0.0, end=1.0)
            )
            predictions.append(
                dict(
                    video_id=row["video_id"],
                    label=row["label"],
                    score=prediction.score,
                    split="test",
                )
            )
            if index % 10 == 0:
                print(
                    f"{args.dataset}/{entry['model_id']}: {index}/{len(rows)}",
                    flush=True,
                )
        write(folder / "test.json", predictions)
        measured = metrics(
            [r["label"] for r in predictions],
            [r["score"] for r in predictions],
            entry["threshold"],
        )
        measured["balanced_accuracy"] = (
            measured["recall"] + measured["specificity"]
        ) / 2
        report = dict(
            metrics=measured,
            videos=len(rows),
            raw_videos=PROFILES[args.dataset]["count"],
            dataset=args.dataset,
            scope="External cross-dataset evaluation after heuristic overlap screening; independence not certified",
            confidence=group_intervals(
                [dict(r, threshold=entry["threshold"]) for r in predictions], rows
            ),
            artifact_sha256=entry["sha256"],
            protocol_sha256=selection["protocol_sha256"],
            manifest_sha256=checksum(output / "manifest.csv"),
            predictions_sha256=checksum(folder / "test.json"),
            evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        if source_admission_sha256 is not None:
            report["source_admission_sha256"] = source_admission_sha256
        if is_airtlab:
            report.update(
                source_corpus_videos=350,
                source_inventory_sha256=selection["source_inventory_sha256"],
                reference_audits_sha256=selection["reference_audits_sha256"],
                scope="External predeclared 120-clip cam2 subset of AIRTLab (350 total clips); publisher event groups; shared room/actors and pretraining independence not certified",
            )
        write(folder / "metrics.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
