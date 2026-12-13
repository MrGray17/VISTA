"""Real decoder, API, persistence, worker and clip extraction in one vertical test."""

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import select

os.environ.setdefault(
    "VISTA_DATABASE_URL", f"sqlite:///{Path(tempfile.mkdtemp()) / 'vista-test.db'}"
)
os.environ["VISTA_MOCK_ENABLED"] = "true"

from app.api import app  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import AnalysisJob, Base, Incident, ReviewEvent, SessionLocal, Video, engine  # noqa: E402
from app.worker import claim_job, fail_job, heartbeat, process_job  # noqa: E402


def test_upload_analysis_review_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(settings, "mock_enabled", True)
    monkeypatch.setattr(settings, "mock_scenario", "sustained")
    Base.metadata.create_all(engine)
    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 48))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    writer.release()
    client = TestClient(app)
    with source.open("rb") as stream:
        response = client.post(
            "/api/v1/videos", files={"file": ("sample.mp4", stream, "video/mp4")}
        )
    assert response.status_code == 201, response.text
    video_id = response.json()["id"]
    assert client.get(f"/api/v1/videos/{video_id}/content").status_code == 200
    response = client.post("/api/v1/analyses", json={"video_id": video_id})
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    assert client.get(f"/api/v1/analyses?video_id={video_id}").json()["items"][0]["video_filename"] == "sample.mp4"
    assert claim_job("test-worker") == job_id
    process_job(job_id, "test-worker")
    assert client.get(f"/api/v1/analyses/{job_id}").json()["status"] == "COMPLETED"
    assert client.post(f"/api/v1/analyses/{job_id}/cancel").status_code == 409
    assert client.post(f"/api/v1/analyses/{job_id}/retry").status_code == 409
    history = client.get(f"/api/v1/analyses/{job_id}/predictions").json()
    assert history["available"] and len(history["items"]) > 0
    assert all(0 <= point["score"] <= 1 for point in history["items"])
    incidents = client.get("/api/v1/incidents").json()["items"]
    own = [i for i in incidents if i["job_id"] == job_id]
    assert len(own) == 1
    incident = own[0]
    assert incident["video_filename"] == "sample.mp4"
    alert = next(a for a in client.get("/api/v1/alerts").json()["items"] if a["incident_id"] == incident["id"])
    assert alert["model_id"] == "mock"
    assert incident["start_seconds"] >= 0
    assert incident["end_seconds"] <= 5
    assert client.get(f"/api/v1/incidents/{incident['id']}/clip").status_code == 200
    stats = client.get("/api/v1/statistics").json()
    assert stats["incidents"] >= 1
    assert len(stats["activity"]) == 7
    assert sum(day["count"] for day in stats["activity"]) >= 1
    assert (
        client.patch(
            f"/api/v1/incidents/{incident['id']}/review",
            json={
                "status": "CONFIRMED",
                "reviewer": "Reviewer A",
                "note": "<script>alert(1)</script>",
            },
        ).json()["review_status"]
        == "CONFIRMED"
    )
    history = client.get(f"/api/v1/incidents/{incident['id']}/reviews").json()
    assert history["identity_verified"] is False
    assert history["items"][0]["reviewer"] == "Reviewer A"
    assert history["items"][0]["previous_status"] == "PENDING"
    exported = client.get(f"/api/v1/analyses/{job_id}/report")
    assert exported.status_code == 200
    assert "SYNTHETIC DEMONSTRATION" in exported.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in exported.text
    assert "<script>alert(1)</script>" not in exported.text
    assert client.delete(f"/api/v1/videos/{video_id}").status_code == 204
    with SessionLocal() as db:
        assert not db.scalars(
            select(ReviewEvent).where(ReviewEvent.incident_id == incident["id"])
        ).all()
    assert client.get(f"/api/v1/videos/{video_id}").status_code == 404
    assert client.get("/api/v1/analytics").status_code == 200
    assert client.get("/api/v1/system").status_code == 200


def test_upload_and_submission_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    Base.metadata.create_all(engine)
    client = TestClient(app)
    assert client.post("/api/v1/videos", files={"file": ("bad.exe", b"bad")}).status_code == 415
    assert (
        client.post("/api/v1/videos", files={"file": ("bad.mp4", b"not a video")}).status_code
        == 422
    )
    assert not list((tmp_path / "videos").iterdir())
    assert (
        client.post(
            "/api/v1/analyses", json={"video_id": "missing", "model_id": "missing"}
        ).status_code
        == 409
    )
    assert (
        client.post("/api/v1/analyses", json={"video_id": "missing", "threshold": 2}).status_code
        == 422
    )
    assert client.get("/health").headers.get("X-Request-ID")


def test_worker_owner_fencing_and_retry():
    Base.metadata.create_all(engine)
    with SessionLocal.begin() as db:
        video = Video(
            filename="fencing.mp4",
            storage_key="fencing-test.mp4",
            file_size=1,
            duration=1,
            width=1,
            height=1,
            fps=1,
        )
        db.add(video)
        db.flush()
        job = AnalysisJob(video_id=video.id, model_id="mock", model_version="1", config={})
        db.add(job)
        db.flush()
        job_id, video_id = job.id, video.id
    assert claim_job("owner-a") == job_id
    assert not heartbeat(job_id, "owner-b", 0.5)
    assert heartbeat(job_id, "owner-a", 0.5)
    fail_job(job_id, "owner-b", OSError("stale"))
    with SessionLocal() as db:
        assert db.get(AnalysisJob, job_id).status == "PROCESSING"
    fail_job(job_id, "owner-a", OSError("temporary"))
    with SessionLocal() as db:
        job = db.get(AnalysisJob, job_id)
        assert job.status == "PENDING"
        assert job.next_retry_at is not None
    with SessionLocal.begin() as db:
        db.delete(db.get(Video, video_id))


def test_pagination_and_filters_cover_older_records():
    Base.metadata.create_all(engine)
    ids = []
    with SessionLocal.begin() as db:
        for index in range(2):
            video = Video(
                filename=f"pagination-{index}.mp4",
                storage_key=f"pagination-{index}",
                duration=3,
                fps=1,
                width=16,
                height=16,
                file_size=1,
            )
            db.add(video)
            db.flush()
            ids.append(video.id)
        for index in range(24):
            video_id = ids[0] if index < 23 else ids[1]
            job = AnalysisJob(
                video_id=video_id, model_id="mock", model_version="1", config={}, status="COMPLETED"
            )
            db.add(job)
            db.flush()
            db.add(
                Incident(
                    video_id=video_id,
                    job_id=job.id,
                    ordinal=0,
                    start_seconds=0,
                    end_seconds=2,
                    max_score=0.9,
                    avg_score=0.8,
                    model_id="mock",
                    model_version="1",
                    review_status="CONFIRMED" if index % 2 == 0 else "PENDING",
                )
            )
    client = TestClient(app)
    try:
        first = client.get("/api/v1/analyses", params={"video_id": ids[0], "limit": 20}).json()
        second = client.get(
            "/api/v1/analyses", params={"video_id": ids[0], "limit": 20, "offset": 20}
        ).json()
        assert first["total"] == second["total"] == 23
        assert len(first["items"]) == 20 and len(second["items"]) == 3
        assert not {r["id"] for r in first["items"]} & {r["id"] for r in second["items"]}
        reviewed = client.get(
            "/api/v1/incidents", params={"video_id": ids[0], "review_status": "CONFIRMED"}
        ).json()
        assert reviewed["total"] == 12
        assert all(
            i["review_status"] == "CONFIRMED" and i["video_id"] == ids[0] for i in reviewed["items"]
        )
        job_id = second["items"][0]["id"]
        history = client.get("/api/v1/incidents", params={"job_id": job_id}).json()
        assert history["total"] == 1 and history["items"][0]["job_id"] == job_id
        assert client.get("/api/v1/incidents?review_status=INVALID").status_code == 422
        assert client.get("/api/v1/videos?search=pagination-1").json()["total"] == 1
    finally:
        with SessionLocal.begin() as db:
            for video_id in ids:
                db.delete(db.get(Video, video_id))


def test_comparison_is_atomic_and_snapshots_settings(monkeypatch):
    from app import presentation
    from sqlalchemy import func

    Base.metadata.create_all(engine)
    monkeypatch.setattr(
        presentation,
        "resolve",
        lambda model_id, version: dict(
            model_id=model_id,
            version="dev",
            threshold=0.6,
            sample_fps=8 if model_id == "first" else 2,
        ),
    )
    monkeypatch.setattr(
        presentation,
        "available_models",
        lambda: [{"id": name, "version": "dev", "available": True} for name in ["first", "second"]],
    )
    with SessionLocal.begin() as db:
        video = Video(
            filename="compare-test.mp4",
            storage_key="compare-test",
            duration=2,
            width=16,
            height=16,
            fps=1,
            file_size=1,
        )
        db.add(video)
        db.flush()
        video_id = video.id
    client = TestClient(app)
    selectors = [{"model_id": "first"}, {"model_id": "second"}]
    try:
        assert (
            client.post(
                "/api/v1/comparisons",
                json={"video_id": video_id, "models": [selectors[0], selectors[0]]},
            ).status_code
            == 422
        )
        with SessionLocal() as db:
            assert (
                db.scalar(
                    select(func.count(AnalysisJob.id)).where(AnalysisJob.video_id == video_id)
                )
                == 0
            )
        response = client.post(
            "/api/v1/comparisons", json={"video_id": video_id, "models": selectors}
        )
        assert response.status_code == 202, response.text
        assert len(response.json()["jobs"]) == 2
        with SessionLocal() as db:
            jobs = db.scalars(select(AnalysisJob).where(AnalysisJob.video_id == video_id)).all()
            assert len(jobs) == 2
            assert jobs[0].config["clip_seconds"] == jobs[1].config["clip_seconds"]
            assert jobs[0].config["sample_fps"] == jobs[1].config["sample_fps"] == 8
            assert all(j.config["threshold"] == 0.6 and j.status == "PENDING" for j in jobs)
    finally:
        with SessionLocal.begin() as db:
            db.delete(db.get(Video, video_id))
