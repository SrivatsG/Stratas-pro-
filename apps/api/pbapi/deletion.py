"""Deleting a match: the video, every derived artifact and every derived row. One code path for the
owner's delete button and for the retention purge, so both leave the same audit record."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .db import iso, utcnow
from .deps import audit
from .models import (Asset, BallTrack, Calibration, Correction, Event, Insight, InsightFeedback, Job, Match, MatchPlayer, MetricSnapshot,
                     ProcessingRun, Rally, Track, Workspace)
from .storage import Storage, match_prefix


def delete_match_data(db: Session, storage: Storage, match: Match, actor_id: str | None, reason: str | None) -> dict:
    """Remove everything about a match except a tombstone row and the audit trail. Caller commits."""
    exceptions: list[str] = []
    try:
        files = storage.delete_prefix(match_prefix(match.workspace_id, match.id))
    except Exception as exc:  # noqa: BLE001 - recorded as an exception to the deletion; rows are still removed
        files = 0
        exceptions.append(f"storage: {type(exc).__name__}: {exc}")
    removed = {"files": files}
    runs = select(ProcessingRun.id).where(ProcessingRun.match_id == match.id)
    for name, statement in (
        ("insight_feedback", delete(InsightFeedback).where(InsightFeedback.match_id == match.id)),
        ("insights", delete(Insight).where(Insight.match_id == match.id)),
        ("metric_snapshots", delete(MetricSnapshot).where(MetricSnapshot.match_id == match.id)),
        ("corrections", delete(Correction).where(Correction.match_id == match.id)),
        ("events", delete(Event).where(Event.match_id == match.id)),
        ("rallies", delete(Rally).where(Rally.match_id == match.id)),
        ("ball_tracks", delete(BallTrack).where(BallTrack.match_id == match.id)),
        ("tracks", delete(Track).where(Track.match_id == match.id)),
        ("calibrations", delete(Calibration).where(Calibration.match_id == match.id)),
        ("jobs", delete(Job).where(Job.run_id.in_(runs))),
        ("processing_runs", delete(ProcessingRun).where(ProcessingRun.match_id == match.id)),
        ("assets", delete(Asset).where(Asset.match_id == match.id)),
        ("match_players", delete(MatchPlayer).where(MatchPlayer.match_id == match.id)),
    ):
        removed[name] = db.execute(statement).rowcount
    match.status, match.deleted_at, match.status_detail = "deleted", utcnow(), None
    match.event, match.court, match.score, match.date = None, None, None, None
    audit(db, workspace_id=match.workspace_id, actor_id=actor_id, action="match.deleted", object_type="match", object_id=match.id,
          match_id=match.id, detail={"removed": removed, "exceptions": exceptions, "reason": reason, "completed": not exceptions,
                                     "note": "Copies in storage backups expire on the provider's schedule (docs/data_governance)."})
    return {"deleted": True, "removed": removed, "exceptions": exceptions}


def purge_expired(db: Session, storage: Storage, dry_run: bool = False) -> list[dict]:
    """Delete matches older than their workspace's retention period. Workspaces with no period are skipped."""
    out = []
    now = utcnow()
    for workspace in db.execute(select(Workspace).where(Workspace.retention_days.is_not(None))).scalars():
        cutoff = now - timedelta(days=workspace.retention_days)
        for match in db.execute(select(Match).where(Match.workspace_id == workspace.id, Match.status.notin_(("deleted", "processing")),
                                                    Match.created_at < cutoff)).scalars():
            out.append({"match_id": match.id, "workspace_id": workspace.id, "created_at": iso(match.created_at)})
            if not dry_run:
                delete_match_data(db, storage, match, None, f"retention period of {workspace.retention_days} days")
                db.commit()
    return out
