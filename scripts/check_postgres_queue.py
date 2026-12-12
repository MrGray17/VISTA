"""Queue verification in an isolated disposable PostgreSQL schema."""
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from app import worker
from app.db import AnalysisJob, Base, Video, engine, utcnow


def main():
    if engine.dialect.name != 'postgresql':
        raise RuntimeError('This verification requires PostgreSQL')
    schema = 'vista_test_' + uuid.uuid4().hex
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA {schema}'))
    scoped = engine.execution_options(schema_translate_map={None: schema})
    sessions = sessionmaker(scoped, expire_on_commit=False)
    worker.SessionLocal = sessions
    try:
        Base.metadata.create_all(scoped)
        with sessions.begin() as db:
            video = Video(filename='queue-test.mp4', storage_key=uuid.uuid4().hex, file_size=1,
                          duration=1, width=1, height=1, fps=1)
            db.add(video)
            db.flush()
            for _ in range(2):
                db.add(AnalysisJob(video_id=video.id, model_id='mock', model_version='1.0', config={}))
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(worker.claim_job, owner) for owner in ['first', 'second']]
            claimed = [future.result() for future in futures]
        assert all(claimed) and len(set(claimed)) == 2, claimed
        with sessions.begin() as db:
            job = db.get(AnalysisJob, claimed[0])
            job.lease_until = utcnow() - timedelta(seconds=1)
        assert not worker.heartbeat(claimed[0], 'first', .5)
        assert worker.claim_job('replacement') == claimed[0]
        assert not worker.heartbeat(claimed[0], 'first', .5)
        assert worker.heartbeat(claimed[0], 'replacement', .5)
        worker.fail_job(claimed[0], 'first', ValueError('stale'))
        with sessions() as db:
            assert db.get(AnalysisJob, claimed[0]).status == 'PROCESSING'
        worker.fail_job(claimed[0], 'replacement', OSError('transient'))
        with sessions() as db:
            job = db.get(AnalysisJob, claimed[0])
            assert job.status == 'PENDING' and job.next_retry_at is not None
        with sessions.begin() as db:
            job = db.get(AnalysisJob, claimed[1])
            job.status, job.owner = 'CANCELLED', None
        assert not worker.heartbeat(claimed[1], 'second', .5)
        print('PASS: PostgreSQL concurrent claims, expired lease recovery, stale fencing, retry backoff, cancellation')
    finally:
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA {schema} CASCADE'))


if __name__ == '__main__':
    main()
