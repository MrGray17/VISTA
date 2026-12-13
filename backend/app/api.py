import uuid
import json
import shutil
import logging
import time as clock
from typing import Literal
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import case, func, select, text

from app.config import settings
from app.db import Alert, AnalysisJob, Incident, ReviewEvent, SessionLocal, Video, utcnow
from app.video import inspect_video, normalize_video
from app.registry import available_models, resolve

app = FastAPI(title="Vista API", version="0.1.0")
logger = logging.getLogger("vista.api")


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = uuid.uuid4().hex
    started = clock.perf_counter()
    content_length = request.headers.get("content-length")
    if (
        content_length
        and content_length.isdecimal()
        and int(content_length) > (settings.max_upload_mb + 1) * 1024 * 1024
    ):
        return JSONResponse(
            status_code=413,
            content={
                "error": {"message": "Request exceeds upload limit", "request_id": request_id}
            },
        )
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed request_id=%s", request_id)
        return JSONResponse(
            status_code=500,
            content={"error": {"message": "Internal server error", "request_id": request_id}},
        )
    response.headers["X-Request-ID"] = request_id
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "status": response.status_code,
                "duration_ms": round((clock.perf_counter() - started) * 1000, 2),
            }
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "message": "Invalid request",
                "fields": [{"location": list(e["loc"]), "message": e["msg"]} for e in exc.errors()],
            }
        },
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins.split(","),
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": {"message": exc.detail}})


class AnalysisRequest(BaseModel):
    video_id: str
    model_id: str = "mock"
    model_version: str | None = None
    clip_seconds: float = Field(default=settings.clip_seconds, gt=0, le=30)
    stride_seconds: float = Field(default=settings.stride_seconds, gt=0, le=30)
    sample_fps: float = Field(default=settings.sample_fps, gt=0, le=30)
    threshold: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def bounded_sampling(self):
        if self.clip_seconds * self.sample_fps > 128:
            raise ValueError("A clip may sample at most 128 frames")
        if self.stride_seconds > self.clip_seconds:
            raise ValueError("Stride cannot exceed clip duration and leave gaps")
        return self


class ReviewRequest(BaseModel):
    status: str
    reviewer: str = Field(default="Local operator", min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)


def video_json(video: Video) -> dict:
    return {
        "id": video.id,
        "filename": video.filename,
        "file_size": video.file_size,
        "duration": video.duration,
        "width": video.width,
        "height": video.height,
        "fps": video.fps,
        "created_at": video.created_at,
    }


def job_json(job: AnalysisJob) -> dict:
    return {
        "id": job.id,
        "video_id": job.video_id,
        "model_id": job.model_id,
        "model_version": job.model_version,
        "status": job.status,
        "progress": job.progress,
        "attempt_count": job.attempt_count,
        "error": job.error,
        "config": job.config,
        "created_at": job.created_at,
    }


def incident_json(incident: Incident) -> dict:
    return {
        "id": incident.id,
        "job_id": incident.job_id,
        "video_id": incident.video_id,
        "start_seconds": incident.start_seconds,
        "end_seconds": incident.end_seconds,
        "max_score": incident.max_score,
        "avg_score": incident.avg_score,
        "review_status": incident.review_status,
        "model_id": incident.model_id,
        "model_version": incident.model_version,
        "clip_available": bool(incident.clip_key),
        "created_at": incident.created_at,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return {"status": "ready"}
    except Exception:
        raise HTTPException(503, "Database unavailable")


@app.post("/api/v1/videos", status_code=201)
def upload_video(file: UploadFile = File(...)):
    filename = Path(file.filename or "video").name[:255]
    if Path(filename).suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(415, "Unsupported video extension")
    folder = settings.storage_dir / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    key = f"{uuid.uuid4().hex}{Path(filename).suffix.lower()}"
    path = folder / key
    normalized = folder / f"{uuid.uuid4().hex}.mp4"
    size = 0
    try:
        with path.open("wb") as output:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.max_upload_mb * 1024 * 1024:
                    raise HTTPException(413, "Video exceeds upload limit")
                output.write(chunk)
        if size == 0:
            raise HTTPException(400, "Empty video")
        try:
            inspect_video(path)
            normalize_video(path, normalized)
            metadata = inspect_video(normalized)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        with SessionLocal.begin() as db:
            video = Video(
                filename=filename,
                storage_key=normalized.name,
                file_size=normalized.stat().st_size,
                **metadata,
            )
            db.add(video)
            db.flush()
            result = video_json(video)
        path.unlink(missing_ok=True)
        return result
    except Exception:
        path.unlink(missing_ok=True)
        normalized.unlink(missing_ok=True)
        raise


@app.get("/api/v1/videos")
def list_videos(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0), search: str = ""
):
    with SessionLocal() as db:
        query = select(Video).where(Video.filename.ilike(f"%{search}%"))
        videos = db.scalars(
            query.order_by(Video.created_at.desc()).offset(offset).limit(limit)
        ).all()
        return {
            "items": [video_json(v) for v in videos],
            "total": db.scalar(select(func.count()).select_from(query.subquery())),
        }


@app.get("/api/v1/videos/{video_id}")
def get_video(video_id: str):
    with SessionLocal() as db:
        video = db.get(Video, video_id)
        if not video:
            raise HTTPException(404, "Video not found")
        return video_json(video)


@app.get("/api/v1/videos/{video_id}/content")
def video_content(video_id: str):
    with SessionLocal() as db:
        video = db.get(Video, video_id)
        if not video:
            raise HTTPException(404, "Video not found")
        path = settings.storage_dir / "videos" / video.storage_key
        if not path.is_file():
            raise HTTPException(404, "Video file missing")
        return FileResponse(
            path, media_type="video/mp4", filename=video.filename, content_disposition_type="inline"
        )


@app.delete("/api/v1/videos/{video_id}", status_code=204)
def delete_video(video_id: str):
    with SessionLocal.begin() as db:
        video = db.scalars(select(Video).where(Video.id == video_id).with_for_update()).first()
        if not video:
            raise HTTPException(404, "Video not found")
        locked_jobs = db.scalars(
            select(AnalysisJob).where(AnalysisJob.video_id == video_id).with_for_update()
        ).all()
        if any(j.status == "PROCESSING" for j in locked_jobs):
            raise HTTPException(409, "Cancel active analyses before deleting video")
        paths = [settings.storage_dir / "videos" / video.storage_key]
        paths += [
            settings.storage_dir / "clips" / i.clip_key
            for j in video.jobs
            for i in j.incidents
            if i.clip_key
        ]
        paths += [
            settings.storage_dir / "results" / j.config["history_key"]
            for j in video.jobs
            if j.config.get("history_key")
        ]
        db.delete(video)
    for path in paths:
        path.unlink(missing_ok=True)


@app.post("/api/v1/analyses", status_code=202)
def submit_analysis(body: AnalysisRequest):
    try:
        selected = resolve(body.model_id, body.model_version)
    except (OSError, ValueError) as error:
        raise HTTPException(409, str(error)) from error
    if body.model_id != "mock" and not any(
        m["id"] == body.model_id and m.get("version") == selected["version"] and m["available"]
        for m in available_models()
    ):
        raise HTTPException(409, "Selected model runtime is unavailable")
    with SessionLocal.begin() as db:
        if not db.scalars(select(Video).where(Video.id == body.video_id).with_for_update()).first():
            raise HTTPException(404, "Video not found")
        config = body.model_dump(exclude={"video_id", "model_id", "model_version"}) | {
            "sample_fps": min(
                128 / body.clip_seconds,
                max(body.sample_fps, selected.get("sample_fps", body.sample_fps)),
            ),
            "threshold": body.threshold if body.threshold is not None else selected["threshold"],
            "model_entry": selected,
            "scenario": settings.mock_scenario,
            "merge_gap_seconds": settings.merge_gap_seconds,
            "min_incident_seconds": settings.min_incident_seconds,
        }
        job = AnalysisJob(
            video_id=body.video_id,
            model_id=body.model_id,
            model_version=selected["version"],
            config=config,
        )
        db.add(job)
        db.flush()
        return job_json(job)


@app.get("/api/v1/analyses")
def list_analyses(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0), video_id: str | None = None
):
    with SessionLocal() as db:
        query = select(AnalysisJob)
        if video_id:
            query = query.where(AnalysisJob.video_id == video_id)
        rows = db.execute(
            query.join(Video, Video.id == AnalysisJob.video_id)
            .add_columns(Video.filename)
            .order_by(AnalysisJob.created_at.desc(), AnalysisJob.id)
            .offset(offset)
            .limit(limit)
        ).all()
        return {
            "items": [job_json(job) | {"video_filename": filename} for job, filename in rows],
            "total": db.scalar(select(func.count()).select_from(query.subquery())),
        }


@app.get("/api/v1/analyses/{job_id}")
def get_analysis(job_id: str):
    with SessionLocal() as db:
        job = db.get(AnalysisJob, job_id)
        if not job:
            raise HTTPException(404, "Analysis not found")
        return job_json(job)


@app.get("/api/v1/analyses/{job_id}/predictions")
def prediction_history(job_id: str):
    with SessionLocal() as db:
        job = db.get(AnalysisJob, job_id)
        if not job:
            raise HTTPException(404, "Analysis not found")
        key = job.config.get("history_key")
        if not key:
            return {"items": [], "available": False}
        root = (settings.storage_dir / "results").resolve()
        path = (root / key).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "Prediction history missing")
        return {"items": json.loads(path.read_text(encoding="utf-8")), "available": True}


@app.get("/api/v1/system")
def system_status():
    pulse = settings.storage_dir / "worker-heartbeat"
    age = max(0, utcnow().timestamp() - pulse.stat().st_mtime) if pulse.exists() else None
    storage = settings.storage_dir
    storage.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(storage)
    with SessionLocal() as db:
        queue = dict(
            db.execute(
                select(AnalysisJob.status, func.count(AnalysisJob.id)).group_by(AnalysisJob.status)
            ).all()
        )
        return {
            "queue": queue,
            "worker_last_seen_seconds": age,
            "worker_recently_seen": age is not None and age < settings.lease_seconds * 2,
            "storage": {
                "used_bytes": disk.used,
                "free_bytes": disk.free,
                "total_bytes": disk.total,
            },
            "mock_mode": settings.mock_enabled,
            "defaults": {
                "clip_seconds": settings.clip_seconds,
                "stride_seconds": settings.stride_seconds,
                "sample_fps": settings.sample_fps,
                "threshold": settings.threshold,
            },
        }


@app.get("/api/v1/analytics")
def analytics():
    with SessionLocal() as db:
        duration = Incident.end_seconds - Incident.start_seconds
        duration_bucket = case(
            (duration < 5, "<5s"), (duration < 15, "5–15s"), (duration < 60, "15–60s"), else_="60s+"
        )
        score_bucket = case(
            (Incident.max_score < 0.5, "<0.5"),
            (Incident.max_score < 0.7, "0.5–0.7"),
            (Incident.max_score < 0.9, "0.7–0.9"),
            else_="0.9–1.0",
        )

        def distribution(expression, model):
            return [
                {"name": str(name), "count": count}
                for name, count in db.execute(
                    select(expression, func.count()).select_from(model).group_by(expression)
                ).all()
            ]

        return {
            "durations": distribution(duration_bucket, Incident),
            "scores": distribution(score_bucket, Incident),
            "reviews": distribution(Incident.review_status, Incident),
            "models": distribution(AnalysisJob.model_id, AnalysisJob),
        }


@app.post("/api/v1/analyses/{job_id}/cancel")
def cancel_analysis(job_id: str):
    with SessionLocal.begin() as db:
        job = db.scalars(
            select(AnalysisJob).where(AnalysisJob.id == job_id).with_for_update()
        ).first()
        if not job:
            raise HTTPException(404, "Analysis not found")
        if job.status not in {"PENDING", "PROCESSING"}:
            raise HTTPException(409, "Analysis cannot be cancelled")
        job.status, job.owner, job.lease_until = "CANCELLED", None, None
        return job_json(job)


@app.post("/api/v1/analyses/{job_id}/retry", status_code=202)
def retry_analysis(job_id: str):
    with SessionLocal.begin() as db:
        job = db.scalars(
            select(AnalysisJob).where(AnalysisJob.id == job_id).with_for_update()
        ).first()
        if not job:
            raise HTTPException(404, "Analysis not found")
        if job.status != "FAILED" or job.attempt_count >= job.max_attempts:
            raise HTTPException(409, "Analysis cannot be retried")
        job.status, job.error, job.next_retry_at = "PENDING", None, None
        return job_json(job)


@app.get("/api/v1/incidents")
def list_incidents(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    video_id: str | None = None,
    job_id: str | None = None,
    review_status: Literal["PENDING", "CONFIRMED", "REJECTED"] | None = None,
):
    with SessionLocal() as db:
        query = select(Incident)
        if video_id:
            query = query.where(Incident.video_id == video_id)
        if job_id:
            query = query.where(Incident.job_id == job_id)
        if review_status:
            query = query.where(Incident.review_status == review_status)
        rows = db.execute(
            query.join(Video, Video.id == Incident.video_id)
            .add_columns(Video.filename)
            .order_by(Incident.created_at.desc(), Incident.id)
            .offset(offset)
            .limit(limit)
        ).all()
        return {
            "items": [incident_json(i) | {"video_filename": filename} for i, filename in rows],
            "total": db.scalar(select(func.count()).select_from(query.subquery())),
        }


@app.get("/api/v1/incidents/{incident_id}")
def get_incident(incident_id: str):
    with SessionLocal() as db:
        incident = db.get(Incident, incident_id)
        if not incident:
            raise HTTPException(404, "Incident not found")
        return incident_json(incident)


@app.get("/api/v1/incidents/{incident_id}/clip")
def incident_clip(incident_id: str):
    with SessionLocal() as db:
        incident = db.get(Incident, incident_id)
        if not incident or not incident.clip_key:
            raise HTTPException(404, "Clip not found")
        path = settings.storage_dir / "clips" / incident.clip_key
        if not path.is_file():
            raise HTTPException(404, "Clip file missing")
        return FileResponse(path, media_type="video/mp4", content_disposition_type="inline")


@app.patch("/api/v1/incidents/{incident_id}/review")
def review_incident(incident_id: str, body: ReviewRequest):
    if body.status not in {"CONFIRMED", "REJECTED", "PENDING"}:
        raise HTTPException(422, "Invalid review status")
    with SessionLocal.begin() as db:
        incident = db.scalars(
            select(Incident).where(Incident.id == incident_id).with_for_update()
        ).first()
        if not incident:
            raise HTTPException(404, "Incident not found")
        db.add(
            ReviewEvent(
                incident_id=incident.id,
                previous_status=incident.review_status,
                status=body.status,
                reviewer=body.reviewer,
                note=body.note,
            )
        )
        incident.review_status = body.status
        return incident_json(incident)


@app.get("/api/v1/alerts")
def list_alerts(limit: int = Query(20, ge=1, le=100)):
    with SessionLocal() as db:
        rows = db.execute(
            select(Alert, Incident.model_id).join(Incident)
            .order_by(Alert.created_at.desc(), Alert.id).limit(limit)
        ).all()
        return {
            "items": [
                {
                    "id": a.id,
                    "incident_id": a.incident_id,
                    "kind": a.kind,
                    "model_id": model_id,
                    "read": a.read,
                    "created_at": a.created_at,
                }
                for a, model_id in rows
            ]
        }


@app.patch("/api/v1/alerts/{alert_id}/read")
def mark_alert_read(alert_id: str):
    with SessionLocal.begin() as db:
        alert = db.get(Alert, alert_id)
        if not alert:
            raise HTTPException(404, "Alert not found")
        alert.read = True
        return {"id": alert.id, "read": True}


@app.get("/api/v1/models")
def models():
    return {"items": available_models()}


@app.get("/api/v1/statistics")
def statistics():
    with SessionLocal() as db:
        today = utcnow().date()
        day_expression = func.date(Incident.created_at)
        counts = dict(
            db.execute(
                select(day_expression, func.count(Incident.id))
                .where(
                    Incident.created_at
                    >= datetime.combine(today - timedelta(days=6), time.min, timezone.utc)
                )
                .group_by(day_expression)
            ).all()
        )
        return {
            "videos": db.scalar(select(func.count(Video.id))),
            "completed": db.scalar(
                select(func.count(AnalysisJob.id)).where(AnalysisJob.status == "COMPLETED")
            ),
            "active": db.scalar(
                select(func.count(AnalysisJob.id)).where(
                    AnalysisJob.status.in_(["PENDING", "PROCESSING"])
                )
            ),
            "incidents": db.scalar(select(func.count(Incident.id))),
            "mock_mode": settings.mock_enabled,
            "activity": [
                {"date": day.isoformat(), "count": counts.get(day, counts.get(day.isoformat(), 0))}
                for day in (today - timedelta(days=6 - index) for index in range(7))
            ],
        }


from app.presentation import router as presentation_router  # noqa: E402

app.include_router(presentation_router)
