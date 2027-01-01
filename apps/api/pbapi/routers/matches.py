from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .. import calibration as calib, jobs, schemas, serializers
from ..analytics import service as analytics
from ..config import Settings
from ..db import utcnow
from ..deletion import delete_match_data
from ..deps import audit, current_user, get_db, get_settings, get_storage, match_for, membership
from ..models import Asset, Event, Job, Match, MatchPlayer, Player, ProcessingRun, Rally, Track, User
from ..pipeline import runner
from ..pipeline.video import SUPPORTED_SUFFIXES, container_of
from ..security import check_signature
from ..storage import LocalStorage, Storage, read_range, source_key

router = APIRouter(tags=["matches"])

ACTIVE_RUN = ("queued", "processing")
RIGHTS_TEXT = ("I confirm I have permission to upload and process this footage, and that it may be stored for analysis in this "
               "workspace. It will not be used to train shared models without separate opt-in.")


# ---------- helpers ----------

def _resolve_player(db: Session, workspace_id: str, entry: schemas.TeamPlayer, team: str) -> Player:
    if entry.player_id:
        player = db.get(Player, entry.player_id)
        if player is None or player.workspace_id != workspace_id:
            raise HTTPException(422, f"Player '{entry.name}' is not on this workspace's roster")
        return player
    existing = db.execute(select(Player).where(Player.workspace_id == workspace_id, func.lower(Player.name) == entry.name.lower())).scalars().first()
    if existing is not None:
        return existing
    player = Player(workspace_id=workspace_id, name=entry.name, is_own=team == "us")
    db.add(player)
    db.flush()
    return player


def source_asset(db: Session, match_id: str) -> Asset | None:
    return db.execute(select(Asset).where(Asset.match_id == match_id, Asset.kind == "source_video", Asset.status.in_(("uploaded", "validated")))
                      .order_by(Asset.created_at.desc())).scalars().first()


def latest_run(db: Session, match_id: str) -> ProcessingRun | None:
    return db.execute(select(ProcessingRun).where(ProcessingRun.match_id == match_id).order_by(ProcessingRun.created_at.desc())).scalars().first()


def _run_json(db: Session, run: ProcessingRun | None, full: bool = False) -> dict | None:
    if run is None:
        return None
    job = db.get(Job, jobs.job_id(run.id))
    return serializers.run(run, job.attempts if job else None, full)


def _counts(db: Session, match_ids: list[str]) -> dict[str, dict]:
    out = {m: {"rallies": 0, "shots": 0, "needs_review": 0} for m in match_ids}
    if not match_ids:
        return out
    for mid, n in db.execute(select(Rally.match_id, func.count()).where(Rally.match_id.in_(match_ids), Rally.deleted.is_(False))
                             .group_by(Rally.match_id)).all():
        out[mid]["rallies"] = n
    for mid, n in db.execute(select(Event.match_id, func.count()).where(Event.match_id.in_(match_ids), Event.deleted.is_(False),
                                                                        Event.event_type == "shot").group_by(Event.match_id)).all():
        out[mid]["shots"] = n
    for model, flag in ((Event, Event.deleted), (Rally, Rally.deleted)):
        for mid, n in db.execute(select(model.match_id, func.count()).where(model.match_id.in_(match_ids), flag.is_(False),
                                                                            model.annotation_status == "needs_review").group_by(model.match_id)).all():
            out[mid]["needs_review"] += n
    return out


def _detail(db: Session, match: Match) -> dict:
    asset = source_asset(db, match.id)
    cal = analytics.active_calibration(db, match.id)
    tracks = db.execute(select(func.count()).select_from(Track).where(Track.match_id == match.id)).scalar_one()
    assigned = db.execute(select(func.count()).select_from(Track).where(Track.match_id == match.id, Track.match_player_id.is_not(None))).scalar_one()
    return serializers.match_summary(match, {
        "counts": _counts(db, [match.id])[match.id],
        "asset": serializers.asset(asset) if asset else None,
        "run": _run_json(db, latest_run(db, match.id)),
        "calibration": {"quality": cal.quality, "source": cal.source, "mean_m": cal.mean_m, "n_points": cal.n_points} if cal else None,
        "tracks": {"total": tracks, "assigned": assigned},
    })


# ---------- matches ----------

@router.get("/workspaces/{workspace_id}/matches")
def list_matches(workspace_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    membership(db, user, workspace_id)
    matches = list(db.execute(select(Match).where(Match.workspace_id == workspace_id, Match.status != "deleted")
                              .order_by(Match.date.desc().nulls_last(), Match.created_at.desc())).scalars())
    counts = _counts(db, [m.id for m in matches])
    out = []
    for m in matches:
        run = latest_run(db, m.id) if m.status in ACTIVE_RUN + ("failed",) else None
        out.append(serializers.match_summary(m, {"counts": counts[m.id], "run": _run_json(db, run)}))
    return out


@router.post("/workspaces/{workspace_id}/matches", status_code=201)
def create_match(workspace_id: str, body: schemas.MatchCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    membership(db, user, workspace_id, "edit")
    if not body.rights_confirmed:
        raise HTTPException(422, "Confirm that you have permission to upload and process this footage before creating the match.")
    match = Match(workspace_id=workspace_id, event=body.event, date=body.date, format=body.format, camera_profile=body.camera_profile, view=body.view,
                  court=body.court, score=[g.model_dump() for g in body.score] if body.score else None, rights_status="authorised",
                  rights_confirmed_by=user.id, rights_confirmed_at=utcnow(), created_by=user.id, status="draft")
    db.add(match)
    db.flush()
    for team, entries in (("us", body.team_us), ("them", body.team_them)):
        for position, entry in enumerate(entries):
            player = _resolve_player(db, workspace_id, entry, team)
            db.add(MatchPlayer(match_id=match.id, team=team, position=position, player_id=player.id, name=player.name,
                               in_view=entry.in_view or body.view == "full"))
    audit(db, workspace_id=workspace_id, actor_id=user.id, action="match.created", object_type="match", object_id=match.id, match_id=match.id,
          detail={"rights_acknowledged": RIGHTS_TEXT, "camera_profile": body.camera_profile})
    db.commit()
    db.refresh(match)
    return _detail(db, match)


@router.get("/matches/{match_id}")
def get_match(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    return _detail(db, match_for(db, user, match_id))


@router.patch("/matches/{match_id}")
def update_match(match_id: str, body: schemas.MatchUpdate, user: User = Depends(current_user), db: Session = Depends(get_db),
                 settings: Settings = Depends(get_settings)) -> dict:
    match = match_for(db, user, match_id, "edit")
    changes = body.model_dump(exclude_unset=True)
    changed: dict = {}

    def note(field: str, before, after) -> None:
        if before != after:
            changed[field] = {"from": before, "to": after}

    for field in ("event", "date", "court"):
        if field in changes:
            note(field, getattr(match, field), changes[field])
            setattr(match, field, changes[field])
    if changes.get("camera_profile"):
        note("camera_profile", match.camera_profile, changes["camera_profile"])
        match.camera_profile = changes["camera_profile"]
    if body.view is not None:
        note("view", match.view, body.view)
        match.view = body.view
    if body.players_in_view is not None:
        wanted = set(body.players_in_view)
        if not wanted <= {p.id for p in match.players}:
            raise HTTPException(422, "That player is not in this match")
        names = [p.name for p in match.players if p.in_view]
        for p in match.players:
            p.in_view = p.id in wanted
        note("players_in_view", names, [p.name for p in match.players if p.in_view])
    if body.camera_still is not None:
        note("camera_still", match.camera_still, body.camera_still)
        match.camera_still = body.camera_still
    if "score" in changes:
        new_score = [g.model_dump() for g in body.score] if body.score else None
        note("score", match.score, new_score)
        match.score = new_score
    if body.suppressed_metrics is not None:
        note("suppressed_metrics", match.suppressed_metrics, body.suppressed_metrics)
        match.suppressed_metrics = body.suppressed_metrics
    for team, entries in (("us", body.team_us), ("them", body.team_them)):
        if entries is None:
            continue
        current = [p for p in match.players if p.team == team]
        if len(entries) != len(current):
            raise HTTPException(422, "The number of players on a team cannot change after the match is created")
        for slot, entry in zip(current, entries):
            player = _resolve_player(db, match.workspace_id, entry, team)
            note(f"team_{team}[{slot.position}]", slot.name, player.name)
            slot.player_id, slot.name = player.id, player.name
    if changed:
        match.updated_at = utcnow()
        audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="match.updated", object_type="match", object_id=match.id,
              match_id=match.id, detail={"changed": changed})
    if changed.keys() & {"view", "players_in_view", "camera_still"}:
        analytics.recompute(db, match)        # which positions count has changed
        runner.track_if_court_ready(db, match, settings, user.id)
    db.commit()
    db.refresh(match)
    return _detail(db, match)


@router.get("/matches/{match_id}/history")
def match_history(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    """Audit history of one match: who changed what, when (metadata edits, uploads, corrections, exports)."""
    from ..models import AuditLog

    match = match_for(db, user, match_id)
    rows = db.execute(select(AuditLog, User.name).outerjoin(User, User.id == AuditLog.actor_id)
                      .where(AuditLog.match_id == match.id).order_by(AuditLog.created_at.desc()).limit(300)).all()
    return [serializers.audit_row(a, name) for a, name in rows]


@router.delete("/matches/{match_id}")
def delete_match(match_id: str, body: schemas.DeleteConfirm, user: User = Depends(current_user), db: Session = Depends(get_db),
                 storage: Storage = Depends(get_storage)) -> dict:
    """Delete the video and everything derived from it. Keeps a tombstone and an audit record, nothing else."""
    match = match_for(db, user, match_id, "admin")
    if db.execute(select(ProcessingRun.id).where(ProcessingRun.match_id == match.id, ProcessingRun.status == "processing")).first():
        raise HTTPException(409, "This match is being processed. Wait for it to finish, then delete it.")
    result = delete_match_data(db, storage, match, user.id, body.reason)
    db.commit()
    return result


# ---------- upload ----------

@router.post("/matches/{match_id}/upload", status_code=201)
def request_upload(match_id: str, body: schemas.UploadRequest, user: User = Depends(current_user), db: Session = Depends(get_db),
                   settings: Settings = Depends(get_settings), storage: Storage = Depends(get_storage)) -> dict:
    match = match_for(db, user, match_id, "edit")
    if match.rights_status != "authorised":
        raise HTTPException(409, "Footage rights have not been confirmed for this match")
    suffix = Path(body.filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(422, f"'{suffix or body.filename}' is not a supported video type. Use one of: {', '.join(sorted(SUPPORTED_SUFFIXES))}")
    if body.size_bytes > settings.max_upload_bytes:
        raise HTTPException(413, f"The file is larger than the {settings.max_upload_bytes / 1024 ** 3:.0f} GB limit")
    if source_asset(db, match.id) is not None:
        raise HTTPException(409, "This match already has its video. The original is never replaced: create a new match for a different recording.")
    db.execute(delete(Asset).where(Asset.match_id == match.id, Asset.kind == "source_video", Asset.status == "pending"))
    asset = Asset(workspace_id=match.workspace_id, match_id=match.id, kind="source_video", filename=Path(body.filename).name,
                  content_type=body.content_type or mimetypes.guess_type(body.filename)[0], size_bytes=body.size_bytes, status="pending",
                  created_by=user.id, storage_key="pending")
    db.add(asset)
    db.flush()
    asset.storage_key = source_key(match.workspace_id, match.id, asset.id, asset.filename)
    db.commit()
    return {"asset": serializers.asset(asset), "upload": storage.upload_target(asset.storage_key, asset.id, asset.content_type)}


@router.put("/uploads/{asset_id}", status_code=204)
async def receive_upload(asset_id: str, request: Request, expires: int, sig: str) -> None:
    """Local-storage stand-in for a presigned object-store upload. Authorised by the signed link, not a session."""
    settings: Settings = request.app.state.settings
    storage = request.app.state.storage
    if not isinstance(storage, LocalStorage) or not check_signature(settings.secret_key, "upload", asset_id, expires, sig):
        raise HTTPException(403, "This upload link is not valid or has expired")
    with request.app.state.session_factory() as db:
        asset = db.get(Asset, asset_id)
        if asset is None or asset.status != "pending":
            raise HTTPException(409, "This upload has already been completed or was cancelled")
        key = asset.storage_key
    path = storage.writable(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    total = 0
    try:
        with tmp.open("wb") as out:
            async for chunk in request.stream():
                total += len(chunk)
                if total > settings.max_upload_bytes:
                    raise HTTPException(413, "The file is larger than the allowed size")
                out.write(chunk)
        if total == 0:
            raise HTTPException(422, "The upload was empty")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@router.post("/assets/{asset_id}/complete")
def complete_upload(asset_id: str, user: User = Depends(current_user), db: Session = Depends(get_db),
                    settings: Settings = Depends(get_settings), storage: Storage = Depends(get_storage)) -> dict:
    asset = db.get(Asset, asset_id)
    if asset is None or asset.kind != "source_video":
        raise HTTPException(404, "Not found")
    match = match_for(db, user, asset.match_id, "edit")
    if asset.status != "pending":   # called twice: answer with the current state instead of queueing again
        return {"match": _detail(db, match)}
    if not storage.exists(asset.storage_key):
        raise HTTPException(409, "The video has not finished uploading")
    size = storage.size(asset.storage_key)
    # Checked here as well as at upload: an object-store upload link does not enforce the size,
    # and the file's first bytes must be a video container before any decoder opens it.
    # A rejected file is removed and the asset stays pending, so the same link can be used again.
    problem = None
    if size > settings.max_upload_bytes:
        problem = (413, f"The file is larger than the {settings.max_upload_bytes / 1024 ** 3:.0f} GB limit")
    elif size == 0 or container_of(storage.read_head(asset.storage_key, 12)) is None:
        problem = (422, "This file is not a video we can read. Upload an MP4, MOV, MKV, WebM or AVI recording.")
    if problem:
        storage.delete_key(asset.storage_key)
        audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="video.rejected", object_type="asset", object_id=asset.id,
              match_id=match.id, detail={"filename": asset.filename, "size_bytes": size, "reason": problem[1]})
        db.commit()
        raise HTTPException(*problem)
    asset.size_bytes = size
    asset.status = "uploaded"
    run = runner.new_run(db, match, asset, settings, user.id)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="video.uploaded", object_type="asset", object_id=asset.id,
          match_id=match.id, detail={"filename": asset.filename, "size_bytes": asset.size_bytes, "run_id": run.id})
    db.commit()
    return {"match": _detail(db, match)}


# ---------- video playback ----------

@router.get("/matches/{match_id}/video")
def video_link(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db),
               storage: Storage = Depends(get_storage)) -> dict:
    match = match_for(db, user, match_id)
    asset = source_asset(db, match.id)
    if asset is None:
        raise HTTPException(404, "This match has no video")
    return {"url": storage.media_url(asset.storage_key, asset.id), "asset": serializers.asset(asset)}


@router.get("/media/{asset_id}")
def media(asset_id: str, request: Request, expires: int, sig: str) -> StreamingResponse:
    """Signed, expiring video link with byte-range support (local storage only; S3 serves its own presigned links)."""
    settings: Settings = request.app.state.settings
    storage = request.app.state.storage
    if not isinstance(storage, LocalStorage) or not check_signature(settings.secret_key, "media", asset_id, expires, sig):
        raise HTTPException(403, "This link is not valid or has expired")
    with request.app.state.session_factory() as db:
        asset = db.get(Asset, asset_id)
        if asset is None or not storage.exists(asset.storage_key):
            raise HTTPException(404, "Not found")
        key, content_type = asset.storage_key, asset.content_type or mimetypes.guess_type(asset.filename)[0] or "application/octet-stream"
    path = storage.path(key)
    size = path.stat().st_size
    start, end, status = 0, size - 1, 200
    header = request.headers.get("range")
    if header and header.startswith("bytes="):
        first, _, last = header[6:].split(",")[0].partition("-")
        try:
            if first == "":
                start = max(0, size - int(last))
            else:
                start = int(first)
                end = min(size - 1, int(last)) if last else size - 1
        except ValueError as exc:
            raise HTTPException(416, "Malformed Range header") from exc
        if start >= size or start > end:
            raise HTTPException(416, "Requested range is outside the file", headers={"Content-Range": f"bytes */{size}"})
        status = 206

    def body():
        with path.open("rb") as f:
            yield from read_range(f, start, end)

    headers = {"Accept-Ranges": "bytes", "Content-Length": str(end - start + 1), "Cache-Control": "private, max-age=3600"}
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return StreamingResponse(body(), status_code=status, media_type=content_type, headers=headers)


# ---------- processing status and runs ----------

@router.get("/matches/{match_id}/status")
def match_status(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Small payload for polling: the dashboard shows queue/progress/failure without a page refresh."""
    match = match_for(db, user, match_id)
    return {"id": match.id, "status": match.status, "status_detail": match.status_detail, "run": _run_json(db, latest_run(db, match.id))}


@router.get("/matches/{match_id}/runs")
def list_runs(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    match = match_for(db, user, match_id)
    runs = db.execute(select(ProcessingRun).where(ProcessingRun.match_id == match.id).order_by(ProcessingRun.created_at.desc())).scalars()
    return [_run_json(db, r, full=True) for r in runs]


@router.post("/matches/{match_id}/runs", status_code=201)
def start_run(match_id: str, body: schemas.RunStart | None = None, user: User = Depends(current_user), db: Session = Depends(get_db),
              settings: Settings = Depends(get_settings)) -> dict:
    """Process the match again (retry after a failure, or after models or calibration changed).

    Without a body, an earlier choice to follow players without the court still stands."""
    match = match_for(db, user, match_id, "edit")
    asset = source_asset(db, match.id)
    if asset is None:
        raise HTTPException(409, "Upload a video before processing")
    if db.execute(select(ProcessingRun.id).where(ProcessingRun.match_id == match.id, ProcessingRun.status.in_(ACTIVE_RUN))).first():
        raise HTTPException(409, "This match is already queued or processing")
    earlier = latest_run(db, match.id)
    without_court = body.without_court if body else bool(earlier and (earlier.manifest or {}).get("without_court"))
    run = runner.new_run(db, match, asset, settings, user.id, without_court)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="run.requested", object_type="processing_run", object_id=run.id,
          match_id=match.id, detail={"without_court": True} if without_court else None)
    db.commit()
    return _run_json(db, run, full=True)


@router.get("/court/landmarks")
def court_landmarks() -> list[dict]:
    return calib.landmark_definitions()
