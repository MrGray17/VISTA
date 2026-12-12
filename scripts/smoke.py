"""Smoke test a running Vista Compose stack using a generated, non-sensitive video."""

import json
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"


def call(path, method="GET", body=None, content_type="application/json"):
    payload = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    headers = {"Content-Type": content_type} if payload is not None else {}
    with urlopen(Request(BASE + path, data=payload, method=method, headers=headers), timeout=30) as response:
        raw = response.read()
        return json.loads(raw) if raw and "json" in response.headers.get("Content-Type", "") else raw


def main():
    assert call("/ready")["status"] == "ready"
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "smoke.mp4"
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 48))
        if not writer.isOpened():
            raise RuntimeError("Cannot create smoke video")
        for i in range(20):
            writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
        writer.release()
        boundary = "vista-smoke-boundary"
        upload = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"smoke.mp4\"\r\n"
                  "Content-Type: video/mp4\r\n\r\n").encode() + source.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        video = call("/api/v1/videos", "POST", upload, f"multipart/form-data; boundary={boundary}")
        video_id = video["id"]
        try:
            job = call("/api/v1/analyses", "POST", {"video_id": video_id})
            for _ in range(30):
                state = call(f"/api/v1/analyses/{job['id']}")
                if state["status"] in {"COMPLETED", "FAILED"}:
                    break
                time.sleep(2)
            assert state["status"] == "COMPLETED", state
            incidents = call(f"/api/v1/incidents?job_id={job['id']}")["items"]
            assert len(incidents) == 1, incidents
            incident = incidents[0]
            assert call(f"/api/v1/incidents/{incident['id']}/clip")
            reviewed = call(f"/api/v1/incidents/{incident['id']}/review", "PATCH", {"status": "CONFIRMED", 'reviewer':'Automated smoke test', 'note':'Temporary synthetic fixture; verifies review persistence.'})
            assert reviewed["review_status"] == "CONFIRMED"
            audit = call(f"/api/v1/incidents/{incident['id']}/reviews")
            assert audit['items'][-1]['reviewer'] == 'Automated smoke test'
            assert audit['identity_verified'] is False
            report = call(f"/api/v1/analyses/{job['id']}/report")
            assert b'SYNTHETIC DEMONSTRATION' in report and b'Automated smoke test' in report
            print(json.dumps({"result": "passed", "job_status": state["status"], "incidents": len(incidents),
                              "clip_bytes": len(call(f"/api/v1/incidents/{incident['id']}/clip")), 'review_history':True, 'report_export':True}))
        finally:
            call(f"/api/v1/videos/{video_id}", "DELETE")


if __name__ == "__main__":
    main()
