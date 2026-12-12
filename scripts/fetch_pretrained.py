"""Explicit resumable downloads of the two official transfer-learning weight files."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from vista_ml.data import checksum


def main():
    from torchvision.models import MobileNet_V3_Small_Weights
    from torchvision.models.video import R3D_18_Weights

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["cnn_lstm", "r3d_18", "both"], default="both"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "artifacts/pretrained"
    root.mkdir(parents=True, exist_ok=True)
    weights = {
        "cnn_lstm": MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "r3d_18": R3D_18_Weights.KINETICS400_V1,
    }
    for name, weight in weights.items():
        if args.model not in {name, "both"}:
            continue
        assert urlparse(weight.url).hostname == "download.pytorch.org"
        destination = root / weight.url.rsplit("/", 1)[1]
        prefix = destination.stem.rsplit("-", 1)[1]
        if not destination.exists():
            partial = destination.with_suffix(".partial")
            subprocess.run(
                [
                    "curl.exe" if os.name == "nt" else "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    "--continue-at",
                    "-",
                    "--connect-timeout",
                    "30",
                    "--speed-time",
                    "90",
                    "--speed-limit",
                    "2048",
                    "--output",
                    str(partial),
                    weight.url,
                ],
                check=True,
            )
            if not checksum(partial).startswith(prefix):
                raise ValueError(f"Official hash prefix mismatch: {partial}")
            partial.replace(destination)
        digest = checksum(destination)
        if not digest.startswith(prefix):
            raise ValueError(f"Corrupt local pretrained file: {destination}")
        print(
            json.dumps(
                dict(
                    model=name,
                    source=weight.url,
                    bytes=destination.stat().st_size,
                    sha256=digest,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
