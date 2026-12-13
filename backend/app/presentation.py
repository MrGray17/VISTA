"""Comparison, experiment evidence, review audit and portable analysis reports."""

import html
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.config import settings
from app.db import AnalysisJob, Incident, ReviewEvent, SessionLocal, Video, utcnow
from app.registry import available_models, entries, resolve

router = APIRouter(prefix="/api/v1")


def review_json(event):
    return {
        key: getattr(event, key)
        for key in [
            "id",
            "incident_id",
            "previous_status",
            "status",
            "reviewer",
            "note",
            "created_at",
        ]
    }


@router.get("/incidents/{incident_id}/reviews")
def reviews(incident_id: str):
    with SessionLocal() as db:
        if not db.get(Incident, incident_id):
            raise HTTPException(404, "Incident not found")
        return {
            "items": [
                review_json(event)
                for event in db.scalars(
                    select(ReviewEvent)
                    .where(ReviewEvent.incident_id == incident_id)
                    .order_by(ReviewEvent.created_at, ReviewEvent.id)
                )
            ],
            "identity_verified": False,
        }


class Selector(BaseModel):
    model_id: str
    model_version: str | None = None


class ComparisonRequest(BaseModel):
    video_id: str
    models: list[Selector] = Field(min_length=2, max_length=2)


@router.post("/comparisons", status_code=202)
def compare(body: ComparisonRequest):
    try:
        selected = [resolve(model.model_id, model.model_version) for model in body.models]
    except (OSError, ValueError) as error:
        raise HTTPException(409, str(error)) from error
    if len({(entry["model_id"], entry["version"]) for entry in selected}) != 2:
        raise HTTPException(422, "Choose two distinct model versions")
    available = {(m["id"], m.get("version")) for m in available_models() if m["available"]}
    if any((e["model_id"], e["version"]) not in available for e in selected):
        raise HTTPException(409, "A selected detector is unavailable")
    with SessionLocal.begin() as db:
        if not db.scalars(select(Video).where(Video.id == body.video_id).with_for_update()).first():
            raise HTTPException(404, "Video not found")
        jobs = []
        for entry in selected:
            config = {
                "clip_seconds": settings.clip_seconds,
                "stride_seconds": settings.stride_seconds,
                "sample_fps": min(
                    128 / settings.clip_seconds,
                    max(
                        settings.sample_fps,
                        *(e.get("sample_fps", settings.sample_fps) for e in selected),
                    ),
                ),
                "threshold": entry["threshold"],
                "scenario": settings.mock_scenario,
                "merge_gap_seconds": settings.merge_gap_seconds,
                "min_incident_seconds": settings.min_incident_seconds,
                "model_entry": entry,
            }
            job = AnalysisJob(
                video_id=body.video_id,
                model_id=entry["model_id"],
                model_version=entry["version"],
                config=config,
            )
            db.add(job)
            db.flush()
            jobs.append(
                {"id": job.id, "model_id": job.model_id, "model_version": job.model_version}
            )
        return {"video_id": body.video_id, "jobs": jobs, "score_semantics": "uncalibrated"}


def safe_file(relative: str) -> Path:
    root = settings.model_root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(422, "Invalid evidence path")
    return path


def external_reports(entry):
    reports = {}
    for dataset in ["scfd", "movies", "violentflows", "airtlab120"]:
        path = safe_file(f"reports/external-{dataset}/{entry['model_id']}/metrics.json")
        if path.is_file():
            report = json.loads(path.read_text())
            if report.get("artifact_sha256") == entry["sha256"]:
                reports[dataset] = report
    return reports


@router.get("/experiments")
def experiments():
    result = []
    for entry in entries():
        parent = Path(entry["artifact"]).parent
        evidence = {}
        for name in ["history", "metadata", "data-audit", "exploratory-evaluation"]:
            path = safe_file((parent / (name + ".json")).as_posix())
            evidence[name] = json.loads(path.read_text()) if path.is_file() else None
        result.append(
            {
                "model_id": entry["model_id"],
                "version": entry["version"],
                "architecture": entry["architecture"],
                "frames": entry["frames"],
                "size": entry["size"],
                "sha256": entry["sha256"],
                "manifest_sha256": entry["training_manifest_sha256"],
                "threshold": entry["threshold"],
                "metrics": entry.get("metrics"),
                "history": evidence["history"],
                "metadata": evidence["metadata"],
                "external_evaluations": external_reports(entry),
                "additional_evaluation": (
                    evidence["exploratory-evaluation"]
                    if evidence["exploratory-evaluation"]
                    and evidence["exploratory-evaluation"].get("artifact_sha256") == entry["sha256"]
                    else None
                ),
                "dataset": (
                    {
                        "videos": len(evidence["data-audit"]["videos"]),
                        "errors": len(evidence["data-audit"]["errors"]),
                        "class_counts": evidence["data-audit"]["class_counts"],
                        "splits": {
                            split: sum(
                                v["split"] == split for v in evidence["data-audit"]["videos"]
                            )
                            for split in ["train", "validation", "test"]
                        },
                    }
                    if evidence["data-audit"]
                    else None
                ),
                "limitations": entry.get("limitations"),
                "evidence_available": {
                    kind: safe_file((parent / (kind + ".json")).as_posix()).is_file()
                    for kind in ["history", "metadata", "validation", "exploratory-evaluation"]
                },
            }
        )
    return {"items": result}


@router.get("/experiments/{model_id}/{version}/evidence/{kind}")
def experiment_evidence(model_id: str, version: str, kind: str):
    entry = next(
        (e for e in entries() if e["model_id"] == model_id and e["version"] == version), None
    )
    if not entry:
        raise HTTPException(404, "Experiment not found")
    if kind in {"external-scfd", "external-movies", "external-violentflows", "external-airtlab120"}:
        dataset = kind.removeprefix("external-")
        if dataset not in external_reports(entry):
            raise HTTPException(404, "Matching external evidence unavailable")
        return FileResponse(
            safe_file(f"reports/external-{dataset}/{entry['model_id']}/metrics.json"),
            media_type="application/json",
            filename=f"{model_id}-{version}-{dataset}-evaluation.json",
        )
    if kind not in {"history", "metadata", "validation", "exploratory-evaluation"}:
        raise HTTPException(404, "Evidence not found")
    path = safe_file((Path(entry["artifact"]).parent / (kind + ".json")).as_posix())
    if not path.is_file():
        raise HTTPException(404, "Evidence unavailable")
    return FileResponse(
        path, media_type="application/json", filename=f"{model_id}-{version}-{kind}.json"
    )


@router.get("/analyses/{job_id}/report", response_class=HTMLResponse)
def report(job_id: str):
    with SessionLocal() as db:
        job = db.get(AnalysisJob, job_id)
        if not job:
            raise HTTPException(404, "Analysis not found")
        video = db.get(Video, job.video_id)
        incidents = list(
            db.scalars(
                select(Incident).where(Incident.job_id == job_id).order_by(Incident.start_seconds)
            )
        )

        def escape(value):
            return html.escape(str(value))

        rows = ""
        for incident in incidents:
            history = list(
                db.scalars(
                    select(ReviewEvent)
                    .where(ReviewEvent.incident_id == incident.id)
                    .order_by(ReviewEvent.created_at)
                )
            )
            notes = "".join(
                f"<p>{escape(e.created_at)} / {escape(e.reviewer)}: {escape(e.previous_status)} to {escape(e.status)}<br>{escape(e.note)}</p>"
                for e in history
            )
            rows += f"<tr><td>{incident.start_seconds:.2f} - {incident.end_seconds:.2f}s</td><td>{incident.max_score:.3f}</td><td>{escape(incident.review_status)}{notes}</td></tr>"
        mode = "SYNTHETIC DEMONSTRATION" if job.model_id == "mock" else "EXPERIMENTAL TRAINED MODEL"
        content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>VISTA analysis {escape(job.id)}</title><style>body{{font:14px Arial,sans-serif;color:#222;max-width:960px;margin:45px auto;padding:0 25px;line-height:1.7}}h1{{font-size:28px}}h2{{margin-top:30px;font-size:18px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:12px;border:1px solid #ccc;text-align:left;vertical-align:top}}td p{{font-size:11px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f5;padding:16px}}.notice{{border-left:3px solid #777;padding:10px 16px;background:#f5f5f5}}@media print{{button{{display:none}}body{{margin:0;max-width:none}}tr{{break-inside:avoid}}}}</style><body><button onclick="window.print()">Print / save as PDF</button><h1>VISTA / Analysis report</h1><p class="notice">{mode}. Scores are uncalibrated. Detected intervals require human verification. Reviewer names are self-reported in this local environment.</p><h2>Video and analysis</h2><p>File: {escape(video.filename)}<br>Video ID: {escape(video.id)}<br>Analysis ID: {escape(job.id)}<br>Model: {escape(job.model_id)} / {escape(job.model_version)}<br>Status: {escape(job.status)}<br>Duration: {video.duration:.2f}s / {video.width} x {video.height}<br>Created: {escape(job.created_at)}<br>Completed: {escape(job.completed_at)}<br>Exported UTC: {escape(utcnow())}</p><h2>Configuration snapshot</h2><pre>{escape(json.dumps(job.config, indent=2))}</pre><h2>Detected intervals and review history</h2><table><thead><tr><th>Interval</th><th>Maximum score</th><th>Human review</th></tr></thead><tbody>{rows or '<tr><td colspan="3">No incidents recorded.</td></tr>'}</tbody></table><p>Video-level training labels do not establish temporal localization accuracy. This report is a snapshot; review decisions may subsequently change.</p></body></html>"""
        return HTMLResponse(
            content,
            headers={"Content-Disposition": f'inline; filename="vista-analysis-{job.id}.html"'},
        )
