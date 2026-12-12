"""Charts from an actual audit report; empty datasets remain empty."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(report: dict, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    videos = report["videos"]
    if not videos:
        raise ValueError("No valid videos to explore")
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    counts = report["class_counts"]
    axes[0, 0].bar(
        ["Nonviolence", "Violence"], [counts.get("0", 0), counts.get("1", 0)]
    )
    axes[0, 0].set_title("Video labels")
    for axis, field, title in [
        (axes[0, 1], "duration_seconds", "Duration (s)"),
        (axes[1, 0], "fps", "Frame rate"),
        (axes[1, 1], "file_size", "File size (bytes)"),
    ]:
        axis.hist([v[field] for v in videos], bins=min(20, len(videos)))
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output / "dataset-analysis.png", dpi=150)
    plt.close(figure)
    (output / "report.md").write_text(
        f"# Dataset audit\n\nValid videos: {len(videos)}\n\nErrors: {len(report['errors'])}\n\n"
        f"Manifest SHA-256: {report.get('manifest_sha256', 'not provided')}\n\n"
        "![Distributions](dataset-analysis.png)\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.audit.read_text()), args.output)


if __name__ == "__main__":
    main()
