"""Prepare RWF without changing its official held-out partition or source groups."""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def clean_and_split(rows, seed=42):
    """Unite duplicate-linked sources, protect test groups, then split development."""
    parents = {r["source_group_id"]: r["source_group_id"] for r in rows}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["video_id"]].append(row)
    for copies in by_hash.values():
        if len({r["label"] for r in copies}) != 1:
            raise ValueError("Identical content has conflicting labels")
        for copy in copies[1:]:
            a, b = sorted(
                [find(copies[0]["source_group_id"]), find(copy["source_group_id"])]
            )
            parents[b] = a
    protected = {find(r["source_group_id"]) for r in rows if r["split"] == "val"}
    kept, exclusions, seen = [], [], set()
    # Give held-out data priority over development copies.
    for row in sorted(rows, key=lambda r: (r["split"] != "val", r["relative_path"])):
        group = find(row["source_group_id"])
        if row["split"] == "train" and group in protected:
            reason = "source group linked to official held-out data"
        elif row["video_id"] in seen:
            reason = "exact duplicate"
        else:
            seen.add(row["video_id"])
            kept.append(
                dict(
                    row,
                    source_group_id=group,
                    split="test" if row["split"] == "val" else "train",
                )
            )
            continue
        exclusions.append(dict(relative_path=row["relative_path"], reason=reason))
    sources, buckets = defaultdict(list), defaultdict(list)
    for row in kept:
        sources[row["source_group_id"]].append(row)
    for source, members in sorted(sources.items()):
        if members[0]["split"] == "train":
            buckets[tuple(sorted({r["label"] for r in members}))].append(source)
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
        selected = set(bucket[: round(len(bucket) * 0.2)])
        for source in selected:
            for row in sources[source]:
                row["split"] = "validation"
    return sorted(kept, key=lambda r: r["relative_path"]), exclusions


def prepare(root: Path, output: Path, seed=42):
    rows = []
    for path in sorted(root.rglob("*.avi")):
        relative = path.relative_to(root)
        if len(relative.parts) != 3:
            raise ValueError(f"Unexpected layout: {relative}")
        official, category, _ = relative.parts
        labels = {
            "Train_Fight": "1",
            "Train_NonFight": "0",
            "Val_Fight": "1",
            "Val_NonFight": "0",
        }
        if official not in {"train", "val"} or category not in labels:
            raise ValueError(f"Unknown split/label: {relative}")
        if not category.startswith("Train_" if official == "train" else "Val_"):
            raise ValueError(f"Inconsistent directory: {relative}")
        match = re.fullmatch(r"(.+)_\d+", path.stem)
        if not match:
            raise ValueError(f"Unrecognized source identifier: {relative}")
        source = match[1]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        row = dict(
            video_id="rwf-" + digest[:20],
            relative_path=relative.as_posix(),
            label=labels[category],
            dataset_source="rwf2000",
            split=official,
            source_group_id=source,
        )
        rows.append(row)
    if Counter((r["split"], r["label"]) for r in rows) != {
        ("train", "0"): 800,
        ("train", "1"): 800,
        ("val", "0"): 200,
        ("val", "1"): 200,
    }:
        raise ValueError(
            "Expected all 2000 videos with official balanced 1600/400 split"
        )
    rows, exclusions = clean_and_split(rows, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        videos=len(rows),
        source_groups=len({r["source_group_id"] for r in rows}),
        exclusions=exclusions,
        original_videos=2000,
        seed=seed,
        manifest_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        split_class_counts={
            s: dict(Counter(r["label"] for r in rows if r["split"] == s))
            for s in ["train", "validation", "test"]
        },
        protocol="Official val is final test; 20% of official train source-prefix groups is internal validation.",
        limitations="Filename prefixes approximate original sources; visually similar reuploads are not excluded.",
    )
    output.with_suffix(".protocol.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            prepare(
                ROOT / "data/datasets/rwf2000/RWF-2000", ROOT / "data/rwf-manifest.csv"
            ),
            indent=2,
        )
    )
