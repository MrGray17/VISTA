"""Verify a >1 MiB upload and byte-range playback through the frontend proxy."""

import json
import argparse
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    video_id = None
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic-proxy-check.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240)
        )
        assert writer.isOpened()
        rng = np.random.default_rng(42)
        for _ in range(60):
            writer.write(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8))
        writer.release()
        assert path.stat().st_size > 1024 * 1024
        boundary = "vista-proxy-test"
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                "Content-Type: video/x-msvideo\r\n\r\n"
            ).encode()
            + path.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        try:
            request = Request(
                base + "/api/v1/videos",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            with urlopen(request, timeout=300) as response:
                assert response.status == 201
                video_id = json.load(response)["id"]
            request = Request(
                base + f"/api/v1/videos/{video_id}/content",
                headers={"Range": "bytes=0-1023"},
            )
            with urlopen(request, timeout=30) as response:
                assert response.status == 206 and len(response.read()) == 1024
                assert response.headers["Content-Range"].startswith("bytes 0-1023/")
            print(
                json.dumps(
                    dict(
                        result="passed",
                        upload_bytes=path.stat().st_size,
                        proxy_upload=True,
                        byte_range_playback=True,
                        fixture="synthetic random video only",
                    )
                )
            )
        finally:
            if video_id:
                with urlopen(
                    Request(base + f"/api/v1/videos/{video_id}", method="DELETE")
                ) as response:
                    assert response.status == 204


if __name__ == "__main__":
    main()
