"""Database rows -> JSON for the dashboard."""

from __future__ import annotations

from .db import iso
from .models import (Asset, AuditLog, Calibration, Correction, Event, Insight, Match, Membership, Player, ProcessingRun, Rally, Track,
                     User, Workspace)
from .serving import guessed_winner
from .storage import LIBRARY


def user(u: User) -> dict:
    return {"id": u.id, "email": u.email, "name": u.name}


def workspace(w: Workspace, role: str | None = None) -> dict:
    return {"id": w.id, "name": w.name, "owner_id": w.owner_id, "retention_days": w.retention_days,
            "training_opt_in": w.training_opt_in, "role": role, "created_at": iso(w.created_at)}


def member(m: Membership) -> dict:
    return {"user_id": m.user_id, "name": m.user.name, "email": m.user.email, "role": m.role, "since": iso(m.created_at)}


def player(p: Player) -> dict:
    return {"id": p.id, "name": p.name, "handedness": p.handedness, "is_own": p.is_own, "tier": p.tier, "notes": p.notes}


def initials(name: str) -> str:
    parts = [w for w in name.replace("/", " ").split() if w]
    if not parts:
        return "?"
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()


def match_players(m: Match) -> dict:
    out: dict = {"us": [], "them": []}
    for p in m.players:
        out[p.team].append({"id": p.id, "player_id": p.player_id, "name": p.name, "position": p.position, "initials": initials(p.name),
                            "in_view": m.view != "one_side" or p.in_view})
    return out


def team_title(players: list[dict]) -> str:
    """Surnames; someone not on the roster yet ("Green shirt") is written out."""
    return " / ".join(p["name"].split()[-1] if p["player_id"] else p["name"] for p in players) if players else "—"


def match_summary(m: Match, extra: dict | None = None) -> dict:
    players = match_players(m)
    games = m.score or []
    won = sum(1 for g in games if g["us"] > g["them"])
    lost = sum(1 for g in games if g["them"] > g["us"])
    return {
        "id": m.id, "workspace_id": m.workspace_id, "event": m.event, "date": m.date, "format": m.format,
        "camera_profile": m.camera_profile, "view": m.view, "camera_moved": m.camera_moved, "camera_still": m.camera_still,
        "camera_unsteady": m.camera_unsteady, "clip": {"start_ms": m.clip[0], "end_ms": m.clip[1]} if m.clip else None,
        "group": {"id": m.group.id, "name": m.group.name, "position": m.group_position} if m.group else None, "court": m.court, "score": games,
        "result": {"us": won, "them": lost} if games else None,
        "players": players, "title": {"us": team_title(players["us"]), "them": team_title(players["them"])},
        "status": m.status, "status_detail": m.status_detail, "rights_status": m.rights_status, "is_sample": m.is_sample,
        "suppressed_metrics": m.suppressed_metrics or [], "created_at": iso(m.created_at), "updated_at": iso(m.updated_at),
        **(extra or {}),
    }


def asset(a: Asset) -> dict:
    return {"id": a.id, "kind": a.kind, "name": a.name, "filename": a.filename, "content_type": a.content_type, "size_bytes": a.size_bytes,
            "sha256": a.sha256, "duration_ms": a.duration_ms, "fps": a.fps, "width": a.width, "height": a.height,
            "frame_count": a.frame_count, "codec": a.codec, "status": a.status, "warnings": a.warnings or [],
            "in_place": a.storage_key.startswith(LIBRARY), "created_at": iso(a.created_at)}


def run(r: ProcessingRun, attempts: int | None = None, full: bool = False) -> dict:
    out = {"id": r.id, "match_id": r.match_id, "status": r.status, "stage": r.stage, "progress": r.progress,
           "retrying": bool(r.status == "queued" and r.error), "attempts": attempts, "error": r.error,
           "pipeline_version": r.pipeline_version, "model_versions": r.model_versions or {}, "compute_seconds": r.compute_seconds,
           "gpu_seconds": r.gpu_seconds, "created_at": iso(r.created_at), "started_at": iso(r.started_at), "finished_at": iso(r.finished_at)}
    if full:
        out.update({"manifest": r.manifest or {}, "config_hash": r.config_hash, "input_sha256": r.input_sha256})
    else:
        out["stages"] = {name: {"status": s.get("status"), "detail": s.get("detail"), "warnings": s.get("warnings", [])}
                         for name, s in ((r.manifest or {}).get("stages") or {}).items()}
    return out


def calibration(c: Calibration, lines: list | None = None) -> dict:
    return {"id": c.id, "source": c.source, "landmarks": c.landmarks, "homography": c.homography, "image_width": c.image_width,
            "image_height": c.image_height, "frame_ms": c.frame_ms, "n_points": c.n_points, "mean_px": c.mean_px, "max_px": c.max_px,
            "mean_m": c.mean_m, "quality": c.quality, "created_at": iso(c.created_at), "lines": lines}


def track(t: Track) -> dict:
    from .identity import CHECK_BELOW

    return {"id": t.id, "label": t.label, "match_player_id": t.match_player_id, "start_ms": t.start_ms, "end_ms": t.end_ms,
            "n_points": t.n_points, "mean_confidence": t.mean_confidence, "coverage": t.coverage, "model_version": t.model_version,
            "assigned_by": t.assigned_by if t.match_player_id else None, "assign_confidence": t.assign_confidence,
            "assign_reason": t.assign_reason,
            "needs_check": bool(t.assigned_by == "auto" and t.match_player_id and (t.assign_confidence or 0) < CHECK_BELOW)}


def event(e: Event, hitter: str | None = None) -> dict:
    return {
        "id": e.id, "rally_id": e.rally_id, "timestamp_ms": e.timestamp_ms, "event_type": e.event_type,
        "actor_track_id": e.actor_track_id, "actor_player_id": e.actor_player_id, "hitter_id": hitter, "shot_class": e.shot_class,
        "image_xy": e.image_xy, "court_xy_m": e.court_xy_m, "confidence": e.confidence, "provenance": e.provenance,
        "model_version": e.model_version, "annotation_status": e.annotation_status, "original": e.original,
        "source_clip": {"start_ms": e.clip_start_ms, "end_ms": e.clip_end_ms} if e.clip_start_ms is not None else None,
    }


def rally(r: Rally, number: int, events: list[dict]) -> dict:
    return {
        "id": r.id, "number": number, "start_ms": r.start_ms, "end_ms": r.end_ms, "duration_ms": r.end_ms - r.start_ms, "game": r.game,
        "winner": r.winner, "winner_guessed": guessed_winner(r), "ended_by": r.ended_by, "tags": r.tags or [], "bookmarked": r.bookmarked, "confidence": r.confidence,
        "provenance": r.provenance, "annotation_status": r.annotation_status, "original": r.original, "model_version": r.model_version,
        "needs_review": r.annotation_status == "needs_review" or any(e["annotation_status"] == "needs_review" for e in events),
        "events": events,
    }


def correction(c: Correction, user_name: str | None = None) -> dict:
    return {"id": c.id, "match_id": c.match_id, "object_type": c.object_type, "object_id": c.object_id, "field": c.field,
            "original_value": c.original_value, "corrected_value": c.corrected_value, "reason": c.reason, "user_id": c.user_id,
            "user_name": user_name, "review_status": c.review_status, "guideline_version": c.guideline_version,
            "created_at": iso(c.created_at), "reviewed_at": iso(c.reviewed_at)}


def insight(i: Insight, feedback: dict | None = None) -> dict:
    return {"id": i.id, "key": i.key, "statement": i.statement, "metric_id": i.metric_id, "metric_definition": i.metric_definition,
            "sample": i.sample, "evidence": i.evidence, "confidence": i.confidence, "caveats": i.caveats, "coach_note": i.coach_note,
            "generation_version": i.generation_version, "status": i.status, "feedback": feedback, "created_at": iso(i.created_at)}


def audit_row(a: AuditLog, actor: str | None) -> dict:
    return {"id": a.id, "action": a.action, "object_type": a.object_type, "object_id": a.object_id, "detail": a.detail or {},
            "match_id": a.match_id, "actor_id": a.actor_id, "actor": actor or ("system" if a.actor_id is None else "former member"), "created_at": iso(a.created_at)}
