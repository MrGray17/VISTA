"""Compare locked R3D checkpoints on a locally provided, labelled cohort."""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from evaluate_external import references  # noqa: E402
from fetch_rlvs_subset import REPO as RLVS_REPO, REVISION as RLVS_REVISION  # noqa: E402
from vista_ml.data import checksum, safe_path  # noqa: E402
from vista_ml.hard_negative import measure, paired_intervals  # noqa: E402
from vista_ml.inference import TrainedDetector, read_registry  # noqa: E402
from vista_ml.scene_audit import (  # noqa: E402
    fingerprints,
    overlapping_sources,
    sample_video_frames,
)
from vista_ml.transfer import write  # noqa: E402


def load_cohort(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"video_id", "relative_path", "label", "source_group_id"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Required CSV columns: {sorted(required)}")
        rows = list(reader)
    if any(not row[key] for row in rows for key in required):
        raise ValueError("Cohort contains an empty field")
    if len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("Cohort video IDs must be unique")
    counts = Counter(row["label"] for row in rows)
    if set(counts) != {"0", "1"} or min(counts.values()) < 10:
        raise ValueError("At least 10 clips per binary class are required")
    for label in counts:
        if len({r["source_group_id"] for r in rows if r["label"] == label}) < 2:
            raise ValueError("Each class needs at least two recording groups")
    return rows


def group_mirror_clips(rows, frames):
    groups = list(range(len(rows)))

    def representative(i):
        while groups[i] != i:
            i = groups[i]
        return i

    bank = np.asarray(frames, dtype=np.uint64)
    for i, current in enumerate(bank):
        for j in overlapping_sources(current, bank):
            groups[representative(j)] = representative(i)
    for i, row in enumerate(rows):
        row["source_group_id"] = f"rlvs-scene-{representative(i):03d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--rlvs80", action="store_true", help="Use the pinned mirror cohort protocol"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = load_cohort(args.manifest)
    artifacts = ROOT / "artifacts"
    output = (
        artifacts
        / "reports"
        / ("r3d-rlvs80-comparison" if args.rlvs80 else "r3d-fresh-comparison")
    )
    output.mkdir()
    provenance = {}
    if args.rlvs80:
        selection_path = args.manifest.with_name("selection.json")
        selection = json.loads(selection_path.read_text())
        expected = [{k: str(v) for k, v in r.items()} for r in selection["videos"]]
        if (
            selection["revision"] != RLVS_REVISION
            or selection["repository"] != RLVS_REPO
            or rows != expected
            or Counter(r["label"] for r in rows) != {"0": 40, "1": 40}
        ):
            raise ValueError("RLVS mirror manifest differs from pinned selection")
        provenance = dict(
            selection_sha256=checksum(selection_path),
            protocol_sha256=checksum(ROOT / "docs/rlvs80-protocol.md"),
        )
    v1 = next(
        e
        for e in read_registry(artifacts / "registry.json")
        if (e["model_id"], e["version"]) == ("r3d_18", "rwf-transfer-validation-v1")
    )
    experiment = artifacts / "rwf-r3d-last-block-v1"
    result = json.loads((experiment / "results.json").read_text())
    candidate = result["entry"]
    entries = {"v1": v1, "last_block": candidate}
    detectors = {
        key: TrainedDetector(entry, artifacts) for key, entry in entries.items()
    }
    for detector in detectors.values():
        detector.load()
    write(
        output / "frozen-selection.json",
        dict(
            entries=entries,
            manifest_sha256=checksum(args.manifest),
            experiment_sha256=checksum(experiment / "results.json"),
            frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            **provenance,
        ),
    )
    prior = references(include_external=True)
    airtlab = artifacts / "reports/external-airtlab120/data-audit.json"
    audit = json.loads(airtlab.read_text())
    prior.extend(audit["videos"] + audit["exclusions"])
    previous_hashes = {r["sha256"] for r in prior}
    previous_frames = np.asarray([r["hashes"] for r in prior], dtype=np.uint64)
    verified = []
    seen = set()
    cohort_fingerprints = []
    excluded = []
    for row in rows:
        path = safe_path(args.video_dir.resolve(), row["relative_path"])
        digest = checksum(path)
        if args.rlvs80 and (
            path.stat().st_size != int(row["size"]) or digest != row["sha256"]
        ):
            raise ValueError(
                f"RLVS source differs from mirror inventory: {row['video_id']}"
            )
        repeated = digest in previous_hashes or digest in seen
        if repeated and not args.rlvs80:
            raise ValueError(f"Exact duplicate: {row['video_id']}")
        seen.add(digest)
        rgb, count = sample_video_frames(path, 8, full_decode=True)
        current = fingerprints(rgb)
        matches = overlapping_sources(current, previous_frames)
        if args.rlvs80 and (repeated or matches):
            excluded.append(
                dict(
                    row,
                    frames=count,
                    reason="exact duplicate"
                    if repeated
                    else "possible previous-corpus overlap",
                    matched_sources=[prior[i]["video_id"] for i in matches],
                )
            )
            continue
        if matches:
            raise ValueError(f"Possible previous-corpus overlap: {row['video_id']}")
        if cohort_fingerprints and not args.rlvs80:
            matches = overlapping_sources(current, np.asarray(cohort_fingerprints))
            if any(
                verified[i]["source_group_id"] != row["source_group_id"]
                for i in matches
            ):
                raise ValueError(
                    f"Possible overlap between recording groups: {row['video_id']}"
                )
        cohort_fingerprints.append(current)
        verified.append(dict(row, sha256=digest, frames=count))
    if args.rlvs80:
        group_mirror_clips(verified, cohort_fingerprints)
    write(output / "cohort-audit.json", dict(eligible=verified, exclusions=excluded))
    if any(sum(r["label"] == label for r in verified) < 10 for label in ("0", "1")):
        raise ValueError("Insufficient eligible clips after screening")
    predictions = {key: [] for key in entries}
    for row in verified:
        path = safe_path(args.video_dir.resolve(), row["relative_path"])
        if checksum(path) != row["sha256"]:
            raise ValueError(f"Source changed after audit: {row['video_id']}")
        rgb, _ = sample_video_frames(path, 16)
        clip = SimpleNamespace(frames=rgb, start=0.0, end=1.0)
        for key, detector in detectors.items():
            p = detector.predict(clip)
            predictions[key].append(
                dict(video_id=row["video_id"], label=int(row["label"]), score=p.score)
            )
    labels = [int(r["label"]) for r in verified]
    scores = {
        key: np.asarray([r["score"] for r in values])
        for key, values in predictions.items()
    }
    comparison = {
        key: measure(labels, values, entries[key]["threshold"])
        for key, values in scores.items()
    }
    intervals = paired_intervals(
        labels,
        scores["last_block"] >= candidate["threshold"],
        scores["v1"] >= v1["threshold"],
        [r["source_group_id"] for r in verified],
    )
    write(output / "predictions.json", predictions)
    write(
        output / "metrics.json",
        dict(
            clips=len(verified),
            comparison=comparison,
            candidate_minus_v1_intervals=intervals,
            manifest_sha256=checksum(args.manifest),
            predictions_sha256=checksum(output / "predictions.json"),
            scope=(
                "Pinned RLVS mirror subset with heuristic overlap screening and scene groups"
                if args.rlvs80
                else "Locally supplied cohort with user-provided recording groups and heuristic overlap screening"
            ),
            **provenance,
        ),
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
