"""Strict, streaming dataset audit and deterministic group partitioning."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2

FIELDS = {
    "video_id",
    "relative_path",
    "label",
    "dataset_source",
    "split",
    "source_group_id",
}


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Video path escapes dataset root")
    return path


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not FIELDS.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(FIELDS)}")
        rows = list(reader)
    ids = set()
    groups = {}
    for row in rows:
        if not row["video_id"] or row["video_id"] in ids:
            raise ValueError("Empty or duplicate video ID")
        ids.add(row["video_id"])
        if row["label"] not in {"0", "1"} or row["split"] not in {
            "train",
            "validation",
            "test",
            "unassigned",
        }:
            raise ValueError("Invalid label or split")
        group = (row["dataset_source"], row["source_group_id"] or row["video_id"])
        if group in groups and groups[group] != row["split"]:
            raise ValueError("Source group leaks across splits")
        groups[group] = row["split"]
    return rows


def partition(rows: list[dict], seed: int = 42) -> list[dict]:
    """Keep official assignments; assign unassigned source groups as indivisible units."""
    result = [dict(row) for row in rows]
    groups = {}
    for row in result:
        key = (row["dataset_source"], row["source_group_id"] or row["video_id"])
        groups.setdefault(key, []).append(row)
    rng = random.Random(seed)
    for key in sorted(groups):
        members = groups[key]
        assigned = {r["split"] for r in members if r["split"] != "unassigned"}
        if len(assigned) > 1:
            raise ValueError("Official group split conflict")
        split = (
            next(iter(assigned))
            if assigned
            else rng.choices(["train", "validation", "test"], [0.7, 0.15, 0.15])[0]
        )
        for row in members:
            row["split"] = split
    return result


def audit(root: Path, rows: list[dict]) -> dict:
    videos, errors, hashes = [], [], {}
    for row in rows:
        capture = None
        try:
            path = safe_path(root, row["relative_path"])
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError("Missing or empty file")
            digest = checksum(path)
            if digest in hashes and hashes[digest]["split"] != row["split"]:
                raise ValueError("Exact duplicate leaks across splits")
            duplicate = hashes.get(digest, {}).get("video_id")
            hashes[digest] = row
            capture = cv2.VideoCapture(str(path))
            fps = capture.get(cv2.CAP_PROP_FPS)
            frames = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame is None or frame.size == 0:
                    raise ValueError("Empty decoded frame")
                frames += 1
            expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or frames == 0 or (expected > 0 and frames < expected):
                raise ValueError("Invalid metadata or truncated decode")
            videos.append(
                row
                | {
                    "sha256": digest,
                    "duplicate_of": duplicate,
                    "frames": frames,
                    "duration_seconds": frames / fps,
                    "fps": fps,
                    "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "file_size": path.stat().st_size,
                    "fourcc": int(capture.get(cv2.CAP_PROP_FOURCC)),
                }
            )
        except (OSError, ValueError) as error:
            errors.append({"video_id": row["video_id"], "error": str(error)})
        finally:
            if capture is not None:
                capture.release()
    return {
        "videos": videos,
        "errors": errors,
        "class_counts": dict(Counter(v["label"] for v in videos)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.root, load_manifest(args.manifest))
    report["manifest_sha256"] = checksum(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
