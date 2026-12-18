"""Operational numbers for the pilot: queue health, failures, cost per match, and trust signals.

`pbapi stats` prints these as JSON so they can be read by a person, a cron job or a dashboard.
Nothing here needs a metrics server; every number is a query on tables the product already keeps.
"""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import iso, utcnow
from .models import Asset, Correction, Event, InsightFeedback, Job, Match, ProcessingRun


def collect(db: Session, days: int = 7) -> dict:
    now = utcnow()
    since = now - timedelta(days=days)

    jobs = dict(db.execute(select(Job.status, func.count()).group_by(Job.status)).all())
    oldest = db.execute(select(func.min(Job.available_at)).where(Job.status == "queued")).scalar_one()
    stuck = db.execute(select(func.count()).select_from(Job)
                       .where(Job.status == "running", Job.heartbeat_at < now - timedelta(minutes=15))).scalar_one()

    runs = db.execute(select(ProcessingRun).where(ProcessingRun.created_at >= since)).scalars().all()
    by_status: dict[str, int] = {}
    for run in runs:
        by_status[run.status] = by_status.get(run.status, 0) + 1
    finished = [r for r in runs if r.status in ("completed", "partial")]
    durations = {a.id: a.duration_ms for a in db.execute(select(Asset).where(Asset.id.in_([r.asset_id for r in finished if r.asset_id]))).scalars()}
    per_minute = [r.compute_seconds / (durations[r.asset_id] / 60000) for r in finished
                  if r.asset_id in durations and durations[r.asset_id] and r.compute_seconds]
    retried = db.execute(select(func.count()).select_from(Job).join(ProcessingRun, ProcessingRun.id == Job.run_id)
                         .where(ProcessingRun.created_at >= since, Job.attempts > 1)).scalar_one()

    live = select(Match.id).where(Match.status != "deleted", Match.is_sample.is_(False))
    shots = db.execute(select(func.count()).select_from(Event).where(Event.match_id.in_(live), Event.deleted.is_(False),
                                                                     Event.event_type == "shot")).scalar_one()
    unknown = db.execute(select(func.count()).select_from(Event).where(Event.match_id.in_(live), Event.deleted.is_(False),
                                                                       Event.event_type == "shot", Event.shot_class == "unknown")).scalar_one()
    needs_review = db.execute(select(func.count()).select_from(Event).where(Event.match_id.in_(live), Event.deleted.is_(False),
                                                                            Event.annotation_status == "needs_review")).scalar_one()
    model_shots = db.execute(select(func.count()).select_from(Event).where(Event.match_id.in_(live), Event.deleted.is_(False),
                                                                           Event.provenance == "model_candidate")).scalar_one()
    mean_conf = db.execute(select(func.avg(Event.confidence)).where(Event.match_id.in_(live), Event.deleted.is_(False),
                                                                    Event.provenance == "model_candidate")).scalar_one()
    matches = db.execute(select(func.count()).select_from(Match).where(Match.status != "deleted", Match.is_sample.is_(False))).scalar_one()
    corrections = db.execute(select(func.count()).select_from(Correction).where(Correction.created_at >= since)).scalar_one()
    corrected_matches = db.execute(select(func.count(func.distinct(Correction.match_id))).where(Correction.created_at >= since)).scalar_one()
    feedback = dict(db.execute(select(InsightFeedback.rating, func.count()).where(InsightFeedback.created_at >= since)
                               .group_by(InsightFeedback.rating)).all())
    video_bytes = db.execute(select(func.coalesce(func.sum(Asset.size_bytes), 0)).where(Asset.kind == "source_video")).scalar_one()
    artifact_bytes = db.execute(select(func.coalesce(func.sum(Asset.size_bytes), 0)).where(Asset.kind == "artifact")).scalar_one()

    def share(part: int, whole: int) -> float | None:
        return round(100.0 * part / whole, 1) if whole else None

    return {
        "generated_at": iso(now), "window_days": days,
        "workflow": {
            "jobs": {s: jobs.get(s, 0) for s in ("queued", "running", "done", "failed")},
            "oldest_queued_minutes": round((now - oldest).total_seconds() / 60, 1) if oldest else 0.0,
            "running_without_heartbeat": stuck,
            "runs_by_status": by_status, "runs_retried": retried,
            "failure_rate_pct": share(by_status.get("failed", 0), len(runs)),
        },
        "cost": {
            "compute_seconds_total": round(sum(r.compute_seconds for r in runs), 1),
            "gpu_seconds_total": round(sum(r.gpu_seconds for r in runs), 1),
            "compute_seconds_per_video_minute": round(sum(per_minute) / len(per_minute), 2) if per_minute else None,
            "video_storage_gb": round(video_bytes / 1e9, 3), "artifact_storage_gb": round(artifact_bytes / 1e9, 3),
        },
        "model_drift": {
            "shots": shots, "unknown_share_pct": share(unknown, shots), "needs_review_share_pct": share(needs_review, shots),
            "mean_model_confidence": round(float(mean_conf), 3) if mean_conf is not None else None, "unverified_model_shots": model_shots,
        },
        "user_trust": {
            "matches": matches, "corrections": corrections,
            "corrections_per_corrected_match": round(corrections / corrected_matches, 1) if corrected_matches else None,
            "insight_feedback": {"useful": feedback.get("useful", 0), "not_useful": feedback.get("not_useful", 0)},
        },
        "notes": "Sample matches are left out of the drift and trust numbers. Alert on: oldest_queued_minutes rising, "
                 "running_without_heartbeat > 0, failure_rate_pct, and a climbing unknown_share_pct after a footage or model change.",
    }
