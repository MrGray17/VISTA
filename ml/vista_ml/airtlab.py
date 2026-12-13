"""Pinned, predeclared AIRTLab subset; no video or model-score selection."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

REPOSITORY = "airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos"
COMMIT = "1f7747e104301ccaa82ef5a2f6804b51ced1c398"
TREE_SHA = "88a3cb8d7c83c977faffbd4a3a3194857510f77c"
COHORT_BYTES = 345_502_297


def verify_git_inventory(document, expected_root=TREE_SHA):
    """Reconstruct every Git tree, rooting the file inventory in a pinned hash."""
    if document.get("truncated"):
        raise ValueError("Truncated publisher inventory")
    entries = {}
    children = defaultdict(list)
    for entry in document["tree"]:
        path = PurePosixPath(entry["path"])
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in entry["path"]
            or entry["path"] in entries
        ):
            raise ValueError("Unsafe or duplicate publisher path")
        if entry["type"] not in {"tree", "blob"} or entry["mode"] not in {
            "040000",
            "100644",
            "100755",
        }:
            raise ValueError("Unsupported publisher object")
        entries[entry["path"]] = entry
        children[str(path.parent)].append(entry)
    expected = {
        ".": expected_root,
        **{p: e["sha"] for p, e in entries.items() if e["type"] == "tree"},
    }
    if any(parent not in expected for parent in children):
        raise ValueError("Missing parent tree")
    for parent, digest in expected.items():
        members = sorted(
            children[parent],
            key=lambda e: (
                PurePosixPath(e["path"]).name + ("/" if e["type"] == "tree" else "")
            ).encode(),
        )
        payload = b"".join(
            (e["mode"].lstrip("0") + " " + PurePosixPath(e["path"]).name).encode()
            + b"\0"
            + bytes.fromhex(e["sha"])
            for e in members
        )
        actual = hashlib.sha1(f"tree {len(payload)}\0".encode() + payload).hexdigest()
        if actual != digest:
            raise ValueError(f"Publisher tree mismatch: {parent}")
    return entries


def select_cohort(document):
    entries = verify_git_inventory(document)
    videos = [
        e
        for e in entries.values()
        if e["type"] == "blob" and e["path"].endswith(".mp4")
    ]
    counts = Counter(tuple(PurePosixPath(e["path"]).parts[1:3]) for e in videos)
    if len(videos) != 350 or counts != {
        ("non-violent", "cam1"): 60,
        ("non-violent", "cam2"): 60,
        ("violent", "cam1"): 115,
        ("violent", "cam2"): 115,
    }:
        raise ValueError("Unexpected full AIRTLab source inventory")
    negatives = [e for e in videos if "/non-violent/cam2/" in e["path"]]
    positives = sorted(
        (e for e in videos if "/violent/cam2/" in e["path"]),
        key=lambda e: (e["sha"], e["path"]),
    )[:60]
    selected = sorted(negatives + positives, key=lambda e: e["path"])
    if sum(e["size"] for e in selected) != COHORT_BYTES:
        raise ValueError("Unexpected cohort byte count")
    return [
        dict(
            path=e["path"],
            size=e["size"],
            git_blob_sha1=e["sha"],
            label=0 if "/non-violent/" in e["path"] else 1,
            source_group_id=f"airtlab-{'nonviolent' if '/non-violent/' in e['path'] else 'violent'}-{PurePosixPath(e['path']).stem}",
        )
        for e in selected
    ]


def verify_video(path: Path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    digest = hashlib.sha1(f"blob {expected['size']}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected["git_blob_sha1"]
