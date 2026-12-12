import logging
import json
import os
import signal
import subprocess
import time
import uuid
from contextlib import contextmanager
from threading import Event, Thread
from datetime import timedelta
from pathlib import Path

import imageio_ffmpeg
from sqlalchemy import and_, or_, select, update

from app.config import settings
from app.db import Alert, AnalysisJob, Incident, SessionLocal, Video, utcnow
from app.registry import create_detector
from app.domain import ScoredClip, aggregate_incidents
from app.video import read_clips

log = logging.getLogger("vista.worker")
running = True


def claim_job(owner: str) -> str | None:
    now = utcnow()
    with SessionLocal.begin() as db:
        job = db.scalars(
            select(AnalysisJob)
            .where(
                or_(
                    and_(
                        AnalysisJob.status == "PENDING",
                        or_(AnalysisJob.next_retry_at.is_(None), AnalysisJob.next_retry_at <= now),
                    ),
                    and_(AnalysisJob.status == "PROCESSING", AnalysisJob.lease_until < now),
                )
            )
            .order_by(AnalysisJob.created_at)
            .with_for_update(skip_locked=True)
            .limit(1)
        ).first()
        if not job:
            return None
        if job.attempt_count >= job.max_attempts:
            job.status = "FAILED"
            job.error = "Attempt limit reached"
            return None
        job.status = "PROCESSING"
        job.owner = owner
        job.attempt_count += 1
        job.started_at = now
        job.lease_until = now + timedelta(seconds=settings.lease_seconds)
        job.progress = 0
        return job.id


def heartbeat(job_id: str, owner: str, progress: float) -> bool:
    with SessionLocal.begin() as db:
        result = db.execute(
            update(AnalysisJob)
            .where(
                AnalysisJob.id == job_id,
                AnalysisJob.owner == owner,
                AnalysisJob.status == "PROCESSING",
                AnalysisJob.lease_until > utcnow(),
            )
            .values(
                progress=min(0.99, progress),
                lease_until=utcnow() + timedelta(seconds=settings.lease_seconds),
            )
        )
        return result.rowcount == 1


@contextmanager
def lease_guard(job_id: str, owner: str):
    stopped = Event()

    def renew():
        while not stopped.wait(max(1, settings.lease_seconds / 3)):
            try:
                with SessionLocal.begin() as db:
                    result = db.execute(
                        update(AnalysisJob)
                        .where(
                            AnalysisJob.id == job_id,
                            AnalysisJob.owner == owner,
                            AnalysisJob.status == "PROCESSING",
                            AnalysisJob.lease_until > utcnow(),
                        )
                        .values(lease_until=utcnow() + timedelta(seconds=settings.lease_seconds))
                    )
                    if result.rowcount != 1:
                        return
                (settings.storage_dir / "worker-heartbeat").touch()
            except Exception:
                log.exception("lease_renewal_failed job_id=%s", job_id)
                return

    thread = Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=5)


def extract_clip(source: Path, destination: Path, start: float, end: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.mp4")
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                str(start),
                "-i",
                str(source),
                "-t",
                str(end - start),
                "-an",
                "-c:v",
                "libx264",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
            timeout=180,
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def process_job(job_id: str, owner: str) -> None:
    with lease_guard(job_id, owner):
        _process_job(job_id, owner)


def _process_job(job_id: str, owner: str) -> None:
    with SessionLocal() as db:
        job = db.get(AnalysisJob, job_id)
        if not job or job.owner != owner or job.status != "PROCESSING":
            return
        video = db.get(Video, job.video_id)
        if not video:
            raise ValueError("Video missing")
        video_id, storage_key, duration = video.id, video.storage_key, video.duration
        config = job.config
    detector = create_detector(job.model_id, job.model_version, config)
    detector.load()
    source = settings.storage_dir / "videos" / storage_key
    scores = []
    history = []
    for clip in read_clips(
        source, video_id, config["clip_seconds"], config["stride_seconds"], config["sample_fps"]
    ):
        prediction = detector.predict(clip)
        scores.append(ScoredClip(clip.start, clip.end, prediction.score))
        history.append(
            {
                "start": clip.start,
                "end": clip.end,
                "score": prediction.score,
                "latency_ms": prediction.latency_ms,
            }
        )
        if not heartbeat(job_id, owner, clip.end / duration):
            return
    windows = aggregate_incidents(
        scores, config["threshold"], config["merge_gap_seconds"], config["min_incident_seconds"]
    )
    extracted = []
    for ordinal, window in enumerate(windows):
        key = f"{job_id}-{owner}-{ordinal}.mp4"
        extract_clip(source, settings.storage_dir / "clips" / key, window.start, window.end)
        extracted.append((window, key))
        if not heartbeat(job_id, owner, 0.99):
            return
    results = settings.storage_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    history_key = f"{job_id}-{owner}.json"
    (results / history_key).write_text(json.dumps(history), encoding="utf-8")
    # A single fenced transaction replaces partial output from any earlier attempt.
    with SessionLocal.begin() as db:
        job = db.scalars(
            select(AnalysisJob)
            .where(
                AnalysisJob.id == job_id,
                AnalysisJob.owner == owner,
                AnalysisJob.status == "PROCESSING",
                AnalysisJob.lease_until > utcnow(),
            )
            .with_for_update()
        ).first()
        if not job:
            return
        for prior in list(job.incidents):
            db.delete(prior)
        db.flush()
        for ordinal, (window, key) in enumerate(extracted):
            incident = Incident(
                job_id=job_id,
                video_id=video_id,
                ordinal=ordinal,
                start_seconds=window.start,
                end_seconds=window.end,
                max_score=window.max_score,
                avg_score=window.avg_score,
                model_id=detector.model_id,
                model_version=detector.model_version,
                clip_key=key,
            )
            db.add(incident)
            db.flush()
            db.add(Alert(incident_id=incident.id))
        job.status = "COMPLETED"
        job.config = job.config | {"history_key": history_key}
        job.progress = 1.0
        job.completed_at = utcnow()
        job.owner = None
        job.lease_until = None


def fail_job(job_id: str, owner: str, error: Exception) -> None:
    with SessionLocal.begin() as db:
        job = db.scalars(
            select(AnalysisJob)
            .where(
                AnalysisJob.id == job_id,
                AnalysisJob.owner == owner,
                AnalysisJob.status == "PROCESSING",
            )
            .with_for_update()
        ).first()
        if not job:
            return
        transient = isinstance(error, (OSError, TimeoutError, subprocess.TimeoutExpired))
        retry = transient and job.attempt_count < job.max_attempts
        job.status = "PENDING" if retry else "FAILED"
        job.next_retry_at = (
            utcnow() + timedelta(seconds=min(300, 2**job.attempt_count)) if retry else None
        )
        job.error = f"{type(error).__name__}: {str(error)[:400]}"
        job.owner = None
        job.lease_until = None


def main() -> None:
    global running
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("running", False))
    signal.signal(signal.SIGINT, lambda *_: globals().__setitem__("running", False))
    while running:
        try:
            pulse = settings.storage_dir / "worker-heartbeat"
            pulse.parent.mkdir(parents=True, exist_ok=True)
            pulse.touch()
            owner = str(uuid.uuid4())
            job_id = claim_job(owner)
            if job_id:
                try:
                    process_job(job_id, owner)
                except Exception as error:
                    log.exception("job_failed job_id=%s worker_id=%s", job_id, owner)
                    fail_job(job_id, owner, error)
            else:
                time.sleep(2)
        except Exception:
            log.exception("worker_poll_failed worker_id=%s", owner)
            time.sleep(5)


if __name__ == "__main__":
    main()
