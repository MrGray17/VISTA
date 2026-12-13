"""Acquire a pinned, size-bounded RLVS mirror subset for external testing."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "Baivab001/Real_Time_Violence"
REVISION = "e7f0cc676e8fde82806924f8616c0c011b492a44"
HUB = "https://huggingface.co"
COUNT = 40
MAX_FILE = 1_500_000


def fetch(url, limit):
    with urlopen(url, timeout=25) as stream:
        content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Transfer exceeded its configured limit")
    return content


def choose():
    selected = []
    for label, directory, prefix in [(0, "NonViolence", "NV"), (1, "Violence", "V")]:
        url = f"{HUB}/api/datasets/{REPO}/tree/{REVISION}/{directory}?limit=1000"
        inventory = json.loads(fetch(url, 2_000_000))
        expected = {f"{directory}/{prefix}_{i}" for i in range(1, 1001)}
        paths = [Path(item["path"]) for item in inventory]
        if (
            len(inventory) != 1000
            or {p.with_suffix("").as_posix() for p in paths} != expected
            or any(p.suffix not in {".mp4", ".avi"} for p in paths)
        ):
            raise ValueError(f"Unexpected inventory in {directory}")
        eligible = [
            r
            for r in inventory
            if r["path"].endswith(".mp4") and 0 < r["size"] <= MAX_FILE and r.get("lfs")
        ]
        ordered = sorted(eligible, key=lambda r: (r["lfs"]["oid"], r["path"]))
        if len(ordered) < COUNT:
            raise ValueError(f"Too few bounded files in {directory}")
        for r in ordered[:COUNT]:
            digest = r["lfs"]["oid"]
            if len(digest) != 64 or r["size"] != r["lfs"]["size"]:
                raise ValueError(f"Invalid LFS metadata for {r['path']}")
            int(digest, 16)
            path = r["path"]
            name = Path(path).stem
            selected.append(
                dict(
                    video_id=f"rlvs-{name}",
                    relative_path=path,
                    label=label,
                    source_group_id=f"rlvs-{name}",
                    size=r["size"],
                    sha256=digest,
                )
            )
    return selected


def write_cohort(folder, rows):
    selection = folder / "selection.json"
    record = dict(revision=REVISION, repository=REPO, videos=rows)
    if selection.exists():
        if json.loads(selection.read_text()) != record:
            raise ValueError("Previously pinned cohort differs")
    else:
        selection.write_text(json.dumps(record, indent=2), encoding="utf-8")
    with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def transfer(folder, row):
    path = folder / "clips" / row["relative_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    ):
        return
    url = f"{HUB}/datasets/{REPO}/resolve/{REVISION}/{row['relative_path']}"
    for attempt in range(3):
        try:
            content = fetch(url, row["size"])
            break
        except OSError:
            if attempt == 2:
                raise
    if (
        len(content) != row["size"]
        or hashlib.sha256(content).hexdigest() != row["sha256"]
    ):
        raise ValueError(f"Wrong size or digest: {row['relative_path']}")
    part = path.with_suffix(".mp4.part")
    part.write_bytes(content)
    part.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    rows = choose()
    print(
        f"{len(rows)} clips, {sum(r['size'] for r in rows):,} verified inventory bytes",
        flush=True,
    )
    folder = ROOT / "data/rlvs80"
    folder.mkdir(parents=True, exist_ok=True)
    write_cohort(folder, rows)
    if args.download:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i, _ in enumerate(pool.map(lambda row: transfer(folder, row), rows), 1):
                if i % 10 == 0:
                    print(f"Verified {i}/{len(rows)} files", flush=True)


if __name__ == "__main__":
    main()
