"""Explicit maintenance; stop workers and API before applying orphan cleanup."""

import argparse
from datetime import timedelta

from sqlalchemy import select

from app.config import settings
from app.db import AnalysisJob, Incident, SessionLocal, Video, utcnow


def orphan_files(min_age_hours=24):
    with SessionLocal() as db:
        if db.scalar(
            select(AnalysisJob.id).where(AnalysisJob.status.in_(["PENDING", "PROCESSING"])).limit(1)
        ):
            raise ValueError("Drain the job queue before maintenance")
        references = {
            "videos": set(db.scalars(select(Video.storage_key))),
            "clips": set(db.scalars(select(Incident.clip_key))),
            "results": {
                j.config["history_key"]
                for j in db.scalars(select(AnalysisJob))
                if j.config.get("history_key")
            },
        }
    cutoff = (utcnow() - timedelta(hours=min_age_hours)).timestamp()
    found = []
    for directory, names in references.items():
        root = (settings.storage_dir / directory).resolve()
        if root.exists():
            for path in root.iterdir():
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.name not in names
                    and path.stat().st_mtime < cutoff
                ):
                    found.append(path)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--min-age-hours", type=float, default=24)
    args = parser.parse_args()
    if args.min_age_hours < 0:
        parser.error("Minimum age must be nonnegative")
    for path in orphan_files(args.min_age_hours):
        print(path.name)
        if args.apply:
            path.unlink()


if __name__ == "__main__":
    main()
