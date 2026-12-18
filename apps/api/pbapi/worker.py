"""Job worker. Run it as its own process (`pbapi worker`) or, in development, inside the API process."""

from __future__ import annotations

import logging
import os
import socket
import threading
import traceback

from sqlalchemy import select

from . import jobs
from .models import Job, ProcessingRun
from .pipeline import runner

log = logging.getLogger("pbapi.worker")


class Worker:
    def __init__(self, ctx: runner.WorkerContext, worker_id: str | None = None, poll_seconds: float = 2.0):
        self.ctx = ctx
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}:{threading.get_ident()}"
        self.poll_seconds = poll_seconds

    def run_once(self) -> bool:
        """Process at most one job. Returns True when a job was taken."""
        with self.ctx.session_factory() as db:
            if jobs.recover_stale(db, self.ctx.settings.job_stale_seconds):
                self._sync_failed(db)
            job = jobs.claim(db, self.worker_id)
            if job is None:
                return False
            log.info("job %s started (attempt %s)", job.id, job.attempts)
            try:
                runner.process(self.ctx, db, job)
            except Exception as exc:  # noqa: BLE001 - any stage error becomes a retry or a failed run
                log.exception("job %s failed", job.id)
                db.rollback()
                message = f"{type(exc).__name__}: {exc}"
                job = db.get(Job, job.id)
                detail = message + "\n" + traceback.format_exc(limit=8)
                if jobs.fail(db, job, detail):
                    runner.mark_retrying(db, job.run_id, message)
                else:
                    runner.mark_failed(db, job.run_id, message)
                return True
            job = db.get(Job, job.id)
            jobs.finish(db, job)
            log.info("job %s finished", job.id)
            return True

    def _sync_failed(self, db) -> None:
        """Runs whose job gave up while no worker was looking are marked failed."""
        rows = db.execute(select(ProcessingRun, Job).join(Job, Job.run_id == ProcessingRun.id)
                          .where(ProcessingRun.status.in_(("processing", "queued")), Job.status == "failed")).all()
        for run, job in rows:
            runner.mark_failed(db, run.id, (job.last_error or "worker stopped responding").splitlines()[0])
        for run, job in db.execute(select(ProcessingRun, Job).join(Job, Job.run_id == ProcessingRun.id)
                                   .where(ProcessingRun.status == "processing", Job.status == "queued")).all():
            runner.mark_retrying(db, run.id, (job.last_error or "worker stopped responding").splitlines()[0])

    def run_forever(self, stop: threading.Event) -> None:
        log.info("worker %s waiting for jobs", self.worker_id)
        while not stop.is_set():
            try:
                busy = self.run_once()
            except Exception:  # noqa: BLE001 - keep the loop alive through database hiccups
                log.exception("worker loop error")
                busy = False
            if not busy:
                stop.wait(self.poll_seconds)


def start_thread(ctx: runner.WorkerContext) -> tuple[threading.Thread, threading.Event]:
    stop = threading.Event()
    thread = threading.Thread(target=Worker(ctx).run_forever, args=(stop,), name="pbapi-worker", daemon=True)
    thread.start()
    return thread, stop
