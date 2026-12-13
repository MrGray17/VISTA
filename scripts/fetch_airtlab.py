"""User-run download of a bounded 120-clip AIRTLab cohort, resumable by file."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import subprocess
import sys
from threading import Event
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from vista_ml.airtlab import (  # noqa: E402
    COMMIT,
    COHORT_BYTES,
    REPOSITORY,
    select_cohort,
    verify_video,
)
from vista_ml.data import safe_path  # noqa: E402


def run_transfer(command, cancelled):
    process = subprocess.Popen(command)
    try:
        while process.poll() is None:
            if cancelled.wait(0.2):
                process.terminate()
                process.wait(timeout=5)
                raise InterruptedError("Download paused")
        return process.returncode
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def download_video(curl, row, root, cancelled):
    if cancelled.is_set():
        raise InterruptedError("Download paused")
    target = safe_path(root, row["path"])
    if verify_video(target, row):
        return row["size"]
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".mp4.part")
    if verify_video(temporary, row):
        temporary.replace(target)
        return row["size"]
    if temporary.exists() and temporary.stat().st_size >= row["size"]:
        temporary.write_bytes(b"")
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{row['path']}"
    command = [
        curl,
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "20",
        "--max-time",
        "300",
        "--max-filesize",
        str(row["size"]),
        url,
        "--output",
        str(temporary),
    ]
    resume = temporary.exists() and temporary.stat().st_size > 0
    result = run_transfer(
        command + (["--continue-at", "-"] if resume else []), cancelled
    )
    if result == 33 and resume:
        # Only this incomplete, private working file is reset if HTTP resume is unsupported.
        temporary.write_bytes(b"")
        result = run_transfer(command, cancelled)
    if result or not verify_video(temporary, row):
        raise ValueError(
            f"Incomplete or hash-mismatched download: {row['path']}; rerun to resume"
        )
    temporary.replace(target)
    return row["size"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download", action="store_true", help="Explicitly download video files"
    )
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise ValueError("curl is required; run this script from Git Bash")
    inventory = ROOT / "data/airtlab-source-tree.json"
    inventory.parent.mkdir(parents=True, exist_ok=True)
    if not inventory.exists():
        temporary = inventory.with_suffix(".json.part")
        subprocess.run(
            [
                curl,
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--max-time",
                "60",
                "--max-filesize",
                "2000000",
                f"https://api.github.com/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1",
                "--output",
                str(temporary),
            ],
            check=True,
        )
        select_cohort(json.loads(temporary.read_text()))
        temporary.replace(inventory)
    rows = select_cohort(json.loads(inventory.read_text()))
    print(
        f"Pinned cohort: {len(rows)} clips, 60/class, cam2 only, {COHORT_BYTES:,} bytes (345.5 MB)",
        flush=True,
    )
    if not args.download:
        print("No videos downloaded. Add --download to acquire this cohort.")
        return
    root = ROOT / "data/datasets/airtlab120"
    completed, verified_bytes = 0, 0
    cancelled = Event()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = [
            pool.submit(download_video, curl, row, root, cancelled) for row in rows
        ]
        for future in as_completed(futures):
            verified_bytes += future.result()
            completed += 1
            print(
                f"Verified {completed}/{len(rows)} / {verified_bytes:,}/{COHORT_BYTES:,} bytes",
                flush=True,
            )
    except KeyboardInterrupt:
        cancelled.set()
        print(
            "Paused. Verified files and partial downloads are kept; rerun the same command to resume.",
            flush=True,
        )
        raise SystemExit(130)
    except BaseException:
        cancelled.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    print(
        "All cohort files match their pinned publisher blobs. Videos stay outside Git."
    )


if __name__ == "__main__":
    main()
