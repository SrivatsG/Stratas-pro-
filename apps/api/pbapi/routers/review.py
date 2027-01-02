"""The review workspace: calibration, tracks, rallies, shot events and the corrections they produce.

Rule for every edit here: the first inferred value stays in `original`, the change is written as a
`corrections` row with who and when, and the match's metrics are recomputed in the same transaction.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, undefer

from .. import calibration as calib, naming, schemas, serializers, serving
from ..analytics import service as analytics
from ..config import Settings
from ..db import utcnow
from ..deps import attach_events, audit, current_user, get_db, get_settings, match_for, membership
from ..models import BallTrack, Calibration, Correction, Event, Match, MatchPlayer, ProcessingRun, Rally, Track, User
from ..pipeline import runner

router = APIRouter(tags=["review"])

GUIDELINE_VERSION = "handbook-0.1"
MAX_POINTS = 20000


def _correct(db: Session, match: Match, user: User, object_type: str, object_id: str, field: str, before, after, reason: str | None) -> None:
    db.add(Correction(workspace_id=match.workspace_id, match_id=match.id, object_type=object_type, object_id=object_id, field=field,
                      original_value=json.dumps(before), corrected_value=json.dumps(after), reason=reason, user_id=user.id,
                      guideline_version=GUIDELINE_VERSION))


def _match_player(db: Session, match: Match, match_player_id: str) -> MatchPlayer:
    mp = db.get(MatchPlayer, match_player_id)
    if mp is None or mp.match_id != match.id:
        raise HTTPException(422, "That player is not in this match")
    return mp


def _hitters(db: Session, match_id: str) -> dict[str, str | None]:
    return {t.id: t.match_player_id for t in db.execute(select(Track).where(Track.match_id == match_id)).scalars()}


def _rally_list(db: Session, match: Match) -> list[dict]:
    rallies = list(db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False)).order_by(Rally.start_ms, Rally.id)).scalars())
    hitters = _hitters(db, match.id)
    by_rally: dict[str | None, list[dict]] = {}
    for e in db.execute(select(Event).where(Event.match_id == match.id, Event.deleted.is_(False)).order_by(Event.timestamp_ms, Event.id)).scalars():
        by_rally.setdefault(e.rally_id, []).append(serializers.event(e, e.actor_player_id or hitters.get(e.actor_track_id or "")))
    return [serializers.rally(r, i, by_rally.get(r.id, [])) for i, r in enumerate(rallies, start=1)]


# ---------- calibration ----------

@router.get("/matches/{match_id}/calibration")
def get_calibration(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    match = match_for(db, user, match_id)
    cal = analytics.active_calibration(db, match.id)
    found = None
    if cal is None:
        manifests = db.execute(select(ProcessingRun.manifest).where(ProcessingRun.match_id == match.id).order_by(ProcessingRun.created_at.desc())).scalars()
        found = next((m["court_suggestion"] for m in manifests if m and m.get("court_suggestion")), None)
    return {"calibration": serializers.calibration(cal, calib.court_lines_image(cal.homography) if cal.homography else None) if cal else None,
            "suggestion": calib.suggestion(match, found),
            "landmarks": calib.landmark_definitions()}


@router.put("/matches/{match_id}/calibration")
def put_calibration(match_id: str, body: schemas.CalibrationPut, user: User = Depends(current_user), db: Session = Depends(get_db),
                    settings: Settings = Depends(get_settings)) -> dict:
    """Save the court. Player tracking that was waiting for it starts by itself."""
    match = match_for(db, user, match_id, "edit")
    try:
        fitted = calib.fit({k: list(v) for k, v in body.landmarks.items()}, body.image_width, body.image_height)
    except calib.CalibrationError as exc:
        raise HTTPException(422, str(exc)) from exc
    for old in db.execute(select(Calibration).where(Calibration.match_id == match.id, Calibration.is_active.is_(True))).scalars():
        old.is_active = False
    cal = Calibration(match_id=match.id, source="manual", landmarks={k: list(v) for k, v in body.landmarks.items()},
                      homography=fitted["homography"], image_width=body.image_width, image_height=body.image_height, frame_ms=body.frame_ms,
                      n_points=fitted["n_points"], mean_px=fitted["mean_px"], max_px=fitted["max_px"], mean_m=fitted["mean_m"],
                      quality=fitted["quality"], is_active=True, created_by=user.id)
    db.add(cal)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="calibration.saved", object_type="match", object_id=match.id,
          match_id=match.id, detail={"quality": fitted["quality"], "mean_m": fitted["mean_m"], "n_points": fitted["n_points"]})
    analytics.recompute(db, match)
    runner.track_if_court_ready(db, match, settings, user.id)
    db.commit()
    return {"calibration": serializers.calibration(cal, calib.court_lines_image(cal.homography)), "fit": {
        "notes": fitted["notes"], "outliers": fitted["outliers"], "per_landmark": fitted["per_landmark"]}}


# ---------- tracks and ball ----------

@router.get("/matches/{match_id}/tracks")
def list_tracks(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    match = match_for(db, user, match_id)
    return [serializers.track(t) for t in db.execute(select(Track).where(Track.match_id == match.id).order_by(Track.start_ms, Track.label)).scalars()]


@router.get("/matches/{match_id}/positions")
def positions(match_id: str, from_ms: int = Query(0, ge=0), to_ms: int | None = Query(None, ge=0),
              user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Boxes (image pixels) and, when calibrated, court positions for a time window. Feeds the video overlay and the court view."""
    match = match_for(db, user, match_id)
    cal = analytics.active_calibration(db, match.id)
    homography = analytics.trusted_homography(db, match)
    out = []
    budget = MAX_POINTS
    for t in db.execute(select(Track).where(Track.match_id == match.id).options(undefer(Track.points)).order_by(Track.label)).scalars():
        pts = [p for p in t.points if p[0] >= from_ms and (to_ms is None or p[0] <= to_ms)]
        if len(pts) > budget:
            step = -(-len(pts) // max(1, budget))
            pts = pts[::step]
        budget = max(0, budget - len(pts))
        court_xy = None
        if homography is not None and pts:
            court_xy = [[round(float(x), 2), round(float(y), 2)] for _, x, y in analytics.track_court_points(pts, homography)]
        out.append({"track_id": t.id, "label": t.label, "match_player_id": t.match_player_id, "points": pts, "court": court_xy})
    ball = db.execute(select(BallTrack).where(BallTrack.match_id == match.id).options(undefer(BallTrack.points))).scalars().first()
    ball_pts = [p for p in ball.points if p[0] >= from_ms and (to_ms is None or p[0] <= to_ms)][:MAX_POINTS] if ball else []
    return {"tracks": out, "ball": ball_pts, "calibrated": homography is not None, "image": {"width": cal.image_width, "height": cal.image_height} if cal else None}


@router.patch("/tracks/{track_id}")
def assign_track(track_id: str, body: schemas.TrackUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Say which player a track is (or clear it). This is the identity correction.

    A person's name is final: automatic names never override it, and automatic names that would now put
    the player in two places at once are removed. Giving one player two tracks that are on screen
    together in different places is refused. When every player has a person-given track and some
    tracks were named automatically, the automatic names are worked out again so they follow."""
    track = db.get(Track, track_id)
    if track is None:
        raise HTTPException(404, "Not found")
    match = match_for(db, user, track.match_id, "edit")
    if body.match_player_id is not None:
        mp = _match_player(db, match, body.match_player_id)
        other = naming.person_clash(db, track, body.match_player_id)
        if other is not None:
            raise HTTPException(409, f"{mp.name} is already on #{other.label}, which is on screen at the same time in another place. "
                                     f"Change #{other.label} first, or pick someone else for #{track.label}.")
    changed = track.match_player_id != body.match_player_id or track.assigned_by != "person"
    if changed:
        _correct(db, match, user, "track", track.id, "match_player_id", track.match_player_id, body.match_player_id, body.reason)
        had_auto = db.execute(select(Track.id).where(Track.match_id == match.id, Track.assigned_by == "auto")).first() is not None
        track.match_player_id = body.match_player_id
        track.assigned_by = "person" if body.match_player_id else None
        track.assign_confidence, track.assign_reason = None, None
        if body.match_player_id:
            mp.in_view = True          # named on a track, so the camera does see them
        if body.match_player_id:
            naming.clear_auto_clashes(db, track, body.match_player_id)
        audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="track.assigned", object_type="track", object_id=track.id,
              match_id=match.id, detail={"match_player_id": body.match_player_id})
        db.flush()
        if had_auto:
            try:
                naming.name_tracks(db, match, user.id)
            except naming.NamingError:
                pass   # the coach's own names are not complete or consistent yet; automatic names wait
        analytics.recompute(db, match)
    db.commit()
    return serializers.track(track)


@router.post("/matches/{match_id}/tracks/name-all")
def name_all_tracks(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Name every track from the ones a person named (each player at least once)."""
    match = match_for(db, user, match_id, "edit")
    try:
        summary = naming.name_tracks(db, match, user.id)
    except naming.NamingError as exc:
        raise HTTPException(422, str(exc)) from exc
    db.commit()
    tracks = [serializers.track(t) for t in db.execute(select(Track).where(Track.match_id == match.id).order_by(Track.start_ms, Track.label)).scalars()]
    return {"summary": summary, "tracks": tracks}


@router.post("/matches/{match_id}/tracks/clear-names")
def clear_track_names(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Start over: remove every name on this match's tracks."""
    match = match_for(db, user, match_id, "edit")
    cleared = naming.clear_names(db, match, user.id)
    db.commit()
    return {"cleared": cleared}


# ---------- rallies ----------

@router.get("/matches/{match_id}/rallies")
def list_rallies(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    match = match_for(db, user, match_id)
    hitters = _hitters(db, match.id)
    loose = [serializers.event(e, e.actor_player_id or hitters.get(e.actor_track_id or ""))
             for e in db.execute(select(Event).where(Event.match_id == match.id, Event.deleted.is_(False), Event.rally_id.is_(None))
                                 .order_by(Event.timestamp_ms)).scalars()]
    return {"rallies": _rally_list(db, match), "events_outside_rallies": loose}


def _overlap(db: Session, match_id: str, start: int, end: int, skip: str | None = None) -> Rally | None:
    for r in db.execute(select(Rally).where(Rally.match_id == match_id, Rally.deleted.is_(False))).scalars():
        if r.id != skip and r.start_ms < end and start < r.end_ms:
            return r
    return None


@router.post("/matches/{match_id}/rallies", status_code=201)
def create_rally(match_id: str, body: schemas.RallyCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    match = match_for(db, user, match_id, "edit")
    if _overlap(db, match.id, body.start_ms, body.end_ms):
        raise HTTPException(409, "This overlaps an existing rally. Edit that rally's boundaries instead.")
    rally = Rally(match_id=match.id, start_ms=body.start_ms, end_ms=body.end_ms, game=body.game, winner=body.winner, ended_by=body.ended_by,
                  tags=body.tags, confidence=1.0, provenance="human_label", annotation_status="verified")
    db.add(rally)
    db.flush()
    attach_events(db, match.id)
    naming.refresh_rally_inferences(db, match)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="rally.created", object_type="rally", object_id=rally.id, match_id=match.id)
    analytics.recompute(db, match)
    db.commit()
    return {"rallies": _rally_list(db, match), "id": rally.id}


def _rally(db: Session, user: User, rally_id: str) -> tuple[Rally, Match]:
    rally = db.get(Rally, rally_id)
    if rally is None or rally.deleted:
        raise HTTPException(404, "Not found")
    return rally, match_for(db, user, rally.match_id, "edit")


@router.patch("/rallies/{rally_id}")
def update_rally(rally_id: str, body: schemas.RallyUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    rally, match = _rally(db, user, rally_id)
    sent = body.model_fields_set
    changes: dict = {}
    start = body.start_ms if "start_ms" in sent and body.start_ms is not None else rally.start_ms
    end = body.end_ms if "end_ms" in sent and body.end_ms is not None else rally.end_ms
    if end <= start:
        raise HTTPException(422, "A rally must end after it starts")
    if (start, end) != (rally.start_ms, rally.end_ms):
        if _overlap(db, match.id, start, end, skip=rally.id):
            raise HTTPException(409, "These boundaries overlap another rally")
        if start != rally.start_ms:
            changes["start_ms"] = (rally.start_ms, start)
        if end != rally.end_ms:
            changes["end_ms"] = (rally.end_ms, end)
    if "winner" in sent:
        winner = None if body.winner in (None, "unknown") else body.winner
        if winner != rally.winner:
            changes["winner"] = (rally.winner, winner)
    if "ended_by" in sent and body.ended_by is not None and body.ended_by != rally.ended_by:
        changes["ended_by"] = (rally.ended_by, body.ended_by)
    if "game" in sent and body.game != rally.game:
        changes["game"] = (rally.game, body.game)
    if "tags" in sent and body.tags is not None and body.tags != rally.tags:
        changes["tags"] = (rally.tags, body.tags)

    # Sending the guessed winner back, or verifying the rally as shown, confirms the guess: from now on it counts.
    confirmed = "winner" not in changes and serving.guessed_winner(rally) and (bool(body.verified) or "winner" in sent)
    if confirmed:
        rally.tags = [t for t in (changes.pop("tags", (None, rally.tags))[1] or []) if t != serving.TAG_WINNER]
        rally.original = {**(rally.original or {}), "winner_guess": rally.winner}
    recorded = {"start_ms", "end_ms", "winner", "ended_by"}   # corrections to what was inferred or labelled
    if "winner" in changes and "tags" not in changes:
        rally.tags = [t for t in rally.tags or [] if t not in serving.WINNER_TAGS]   # a person decided: nothing left to check
    for field, (before, after) in changes.items():
        setattr(rally, field, after)
        if field in recorded:
            _correct(db, match, user, "rally", rally.id, field, before, after, body.reason)
    if changes.keys() & recorded and rally.provenance == "model_candidate":
        rally.provenance = "coach_corrected"
    if changes.keys() & recorded or body.verified or confirmed:
        if rally.provenance == "model_candidate":
            rally.provenance = "coach_verified"
        rally.annotation_status = "verified"
    if body.verified is False:
        if rally.provenance == "coach_verified" and not changes.keys() & recorded:
            # only verified, never changed: back to the model's untouched candidate, so a re-run may replace it
            rally.provenance = "model_candidate"
            rally.annotation_status = "needs_review"
            if (rally.original or {}).get("winner_guess"):      # its winner is a guess again
                rally.tags = [*(rally.tags or []), serving.TAG_WINNER]
                rally.original = {k: v for k, v in rally.original.items() if k != "winner_guess"}
        else:
            rally.annotation_status = "unreviewed"
    if body.bookmarked is not None:
        rally.bookmarked = body.bookmarked
    if "start_ms" in changes or "end_ms" in changes:
        attach_events(db, match.id)
        naming.refresh_rally_inferences(db, match)
    elif match.format == "singles" and (confirmed or changes.keys() & {"winner", "game"}):
        naming.refresh_rally_inferences(db, match)      # the winner serves next
    if changes or confirmed or body.verified is not None:
        rally.updated_at = utcnow()
        audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="rally.updated", object_type="rally", object_id=rally.id,
              match_id=match.id, detail={"fields": sorted(changes) or ["verified"]})
        analytics.recompute(db, match)
    db.commit()
    return {"rallies": _rally_list(db, match)}


@router.delete("/rallies/{rally_id}")
def delete_rally(rally_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Remove a rally from the match record (kept in the table, flagged deleted, so the change stays traceable)."""
    rally, match = _rally(db, user, rally_id)
    rally.deleted = True
    _correct(db, match, user, "rally", rally.id, "deleted", False, True, None)
    attach_events(db, match.id)
    naming.refresh_rally_inferences(db, match)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="rally.deleted", object_type="rally", object_id=rally.id, match_id=match.id)
    analytics.recompute(db, match)
    db.commit()
    return {"rallies": _rally_list(db, match)}


# ---------- shot events ----------

@router.post("/matches/{match_id}/events", status_code=201)
def create_event(match_id: str, body: schemas.EventCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    match = match_for(db, user, match_id, "edit")
    if body.actor_player_id is not None:
        _match_player(db, match, body.actor_player_id)
    rally_id = body.rally_id
    if rally_id is not None:
        owner = db.get(Rally, rally_id)
        if owner is None or owner.match_id != match.id or owner.deleted:
            raise HTTPException(422, "That rally is not in this match")
    else:
        owner = next((r for r in db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False))).scalars()
                      if r.start_ms <= body.timestamp_ms <= r.end_ms), None)
        rally_id = owner.id if owner else None
    event = Event(match_id=match.id, rally_id=rally_id, timestamp_ms=body.timestamp_ms, event_type="shot", shot_class=body.shot_class,
                  actor_player_id=body.actor_player_id, confidence=1.0, provenance="human_label", annotation_status="verified",
                  clip_start_ms=max(0, body.timestamp_ms - 1500), clip_end_ms=body.timestamp_ms + 1500)
    db.add(event)
    db.flush()
    if match.format == "singles":
        naming.refresh_rally_inferences(db, match)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="event.created", object_type="shot_event", object_id=event.id,
          match_id=match.id)
    analytics.recompute(db, match)
    db.commit()
    return {"rallies": _rally_list(db, match), "id": event.id}


def _event(db: Session, user: User, event_id: str) -> tuple[Event, Match]:
    event = db.get(Event, event_id)
    if event is None or event.deleted:
        raise HTTPException(404, "Not found")
    return event, match_for(db, user, event.match_id, "edit")


@router.patch("/events/{event_id}")
def update_event(event_id: str, body: schemas.EventUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    event, match = _event(db, user, event_id)
    sent = body.model_fields_set
    changes: dict = {}
    shot_class = "unknown" if body.cannot_determine else body.shot_class if "shot_class" in sent else None
    if shot_class is not None and shot_class != event.shot_class:
        changes["shot_class"] = (event.shot_class, shot_class)
    if "timestamp_ms" in sent and body.timestamp_ms is not None and body.timestamp_ms != event.timestamp_ms:
        changes["timestamp_ms"] = (event.timestamp_ms, body.timestamp_ms)
    if body.clear_actor:
        if event.actor_player_id is not None or event.actor_track_id is not None:
            changes["actor_player_id"] = (event.actor_player_id, None)
    elif "actor_player_id" in sent and body.actor_player_id is not None and body.actor_player_id != event.actor_player_id:
        _match_player(db, match, body.actor_player_id)
        changes["actor_player_id"] = (event.actor_player_id, body.actor_player_id)

    for field, (before, after) in changes.items():
        setattr(event, field, after)
        _correct(db, match, user, "shot_event", event.id, field, before, after, body.reason or ("cannot determine from this angle" if body.cannot_determine else None))
    if body.clear_actor:
        event.actor_track_id = None
    if changes:
        if event.provenance == "model_candidate":
            event.provenance = "coach_corrected"
        event.annotation_status = "verified"
    elif body.verified or body.cannot_determine:
        if event.provenance == "model_candidate":
            event.provenance = "coach_verified"
        event.annotation_status = "verified"
    elif body.verified is False:
        event.annotation_status = "unreviewed"
    if "timestamp_ms" in changes:
        event.clip_start_ms, event.clip_end_ms = max(0, event.timestamp_ms - 1500), event.timestamp_ms + 1500
        attach_events(db, match.id)
        naming.refresh_rally_inferences(db, match)
    elif match.format == "singles" and (changes or body.verified):
        naming.refresh_rally_inferences(db, match)      # one hitter gives the others: the players hit in turn
    if changes or body.verified is not None or body.cannot_determine:
        event.updated_at = utcnow()
        audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="event.updated", object_type="shot_event", object_id=event.id,
              match_id=match.id, detail={"fields": sorted(changes) or ["verified"]})
        analytics.recompute(db, match)
    db.commit()
    return {"rallies": _rally_list(db, match)}


@router.delete("/events/{event_id}")
def delete_event(event_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    event, match = _event(db, user, event_id)
    event.deleted = True
    _correct(db, match, user, "shot_event", event.id, "deleted", False, True, None)
    if match.format == "singles":
        naming.refresh_rally_inferences(db, match)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="event.deleted", object_type="shot_event", object_id=event.id,
          match_id=match.id)
    analytics.recompute(db, match)
    db.commit()
    return {"rallies": _rally_list(db, match)}


# ---------- corrections ----------

@router.get("/matches/{match_id}/corrections")
def list_corrections(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    match = match_for(db, user, match_id)
    rows = db.execute(select(Correction, User.name).join(User, User.id == Correction.user_id).where(Correction.match_id == match.id)
                      .order_by(Correction.created_at.desc()).limit(500)).all()
    return [serializers.correction(c, name) for c, name in rows]


@router.patch("/corrections/{correction_id}")
def review_correction(correction_id: str, body: schemas.CorrectionReview, user: User = Depends(current_user),
                      db: Session = Depends(get_db)) -> dict:
    """Annotation-queue decision: only accepted corrections may enter a future dataset version. Never retrains anything by itself."""
    correction = db.get(Correction, correction_id)
    if correction is None:
        raise HTTPException(404, "Not found")
    membership(db, user, correction.workspace_id, "edit")
    correction.review_status = body.review_status
    correction.reviewed_by = None if body.review_status == "pending" else user.id
    correction.reviewed_at = None if body.review_status == "pending" else utcnow()
    audit(db, workspace_id=correction.workspace_id, actor_id=user.id, action="correction.reviewed", object_type="correction",
          object_id=correction.id, match_id=correction.match_id, detail={"review_status": body.review_status})
    db.commit()
    return serializers.correction(correction, None)
