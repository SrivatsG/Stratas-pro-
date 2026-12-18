"""A small durable work queue in the database.

Why not Redis + Celery: the MVP has one kind of job (process a match) and one worker. A table gives
the properties the requirements ask for — jobs survive restarts, retries are bounded, a stable job id
means re-queueing never duplicates work — with nothing extra to run or pay for. The claim is a
single conditional UPDATE, so several workers can share the queue safely on PostgreSQL.
"""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .db import utcnow
from .models import Job, ProcessingRun


def job_id(run_id: str) -> str:
    return f"run:{run_id}"


def enqueue_run(db: Session, run: ProcessingRun, max_attempts: int) -> Job:
    """Queue a run. Calling it again for the same run re-queues the existing job (idempotent)."""
    job = db.get(Job, job_id(run.id))
    if job is None:
        job = Job(id=job_id(run.id), kind="process_match", run_id=run.id, max_attempts=max_attempts)
        db.add(job)
    elif job.status in {"failed", "done"}:
        job.status, job.attempts, job.last_error, job.finished_at = "queued", 0, None, None
        job.available_at = utcnow()
    return job


def claim(db: Session, worker_id: str) -> Job | None:
    """Take the oldest ready job, or None. Safe with concurrent workers."""
    now = utcnow()
    for _ in range(5):
        candidate = db.execute(select(Job.id).where(Job.status == "queued", Job.available_at <= now)
                               .order_by(Job.created_at).limit(1)).scalar_one_or_none()
        if candidate is None:
            return None
        result = db.execute(update(Job).where(Job.id == candidate, Job.status == "queued")
                            .values(status="running", locked_by=worker_id, heartbeat_at=now, attempts=Job.attempts + 1))
        db.commit()
        if result.rowcount == 1:
            return db.get(Job, candidate, populate_existing=True)
    return None


def heartbeat(db: Session, job: Job) -> None:
    db.execute(update(Job).where(Job.id == job.id).values(heartbeat_at=utcnow()))
    db.commit()


def finish(db: Session, job: Job) -> None:
    job.status, job.finished_at, job.locked_by, job.last_error = "done", utcnow(), None, None
    db.commit()


def fail(db: Session, job: Job, error: str, retry_delay_s: float = 30.0) -> bool:
    """Record a failure. Returns True when the job will be retried."""
    job.last_error = error[:4000]
    job.locked_by = None
    retry = job.attempts < job.max_attempts
    if retry:
        job.status = "queued"
        job.available_at = utcnow() + timedelta(seconds=retry_delay_s * job.attempts)
    else:
        job.status, job.finished_at = "failed", utcnow()
    db.commit()
    return retry


def recover_stale(db: Session, stale_seconds: int) -> int:
    """Re-queue jobs whose worker stopped sending heartbeats (crash or restart)."""
    cutoff = utcnow() - timedelta(seconds=stale_seconds)
    stale = db.execute(select(Job).where(Job.status == "running", Job.heartbeat_at < cutoff)).scalars().all()
    for job in stale:
        fail(db, job, "worker stopped responding", retry_delay_s=0)
    return len(stale)
