"""Runs one processing job: ingest checks -> footage quality -> perception -> analytics.

Every stage writes what it did into the run's manifest (status, duration, warnings, versions), so a
report can be traced to the exact software and models that produced it. Stages are idempotent:
running a job again replaces that match's untouched model output and never duplicates anything.
Anything a coach has edited or verified is kept.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker, undefer

from .. import PIPELINE_VERSION, __version__, calibration as calib, jobs, naming
from ..analytics import glossary, service as analytics
from ..config import Settings
from ..db import utcnow
from ..deps import attach_events, audit
from ..models import Asset, BallTrack, Calibration, Correction, Event, Job, Match, ProcessingRun, Rally, Track
from ..storage import Storage, artifact_key, sha256_file
from . import video
from .perception import STAGES as PERCEPTION_STAGES, Perception

STAGES = ("ingest", "quality", *PERCEPTION_STAGES, "analytics")
UI_TRACK_HZ = 10.0            # tracks are stored at this rate for the dashboard; full-rate files go to object storage
REVIEW_BELOW = 0.7            # model output under this confidence is queued for review
HUMAN = {"human_label", "coach_verified", "coach_corrected"}


@dataclass
class WorkerContext:
    settings: Settings
    session_factory: sessionmaker
    storage: Storage
    perception: Perception


class PermanentFailure(Exception):
    """The input can never be processed (bad file); retrying would not help."""


def config_hash(settings: Settings) -> str:
    models = settings.models_file.read_text(encoding="utf-8") if settings.models_file and settings.models_file.exists() else ""
    payload = {"pipeline": PIPELINE_VERSION, "metrics": glossary.metric_version(), "models": models, "track_hz": UI_TRACK_HZ}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def new_run(db: Session, match: Match, asset: Asset, settings: Settings, requested_by: str | None, without_court: bool = False) -> ProcessingRun:
    """Queue the match. `without_court`: a person chose to follow players although the court is not marked."""
    run = ProcessingRun(match_id=match.id, asset_id=asset.id, status="queued", pipeline_version=PIPELINE_VERSION,
                        config_hash=config_hash(settings), input_sha256=asset.sha256, requested_by=requested_by,
                        manifest={"stages": {}, "without_court": without_court})
    db.add(run)
    db.flush()
    jobs.enqueue_run(db, run, settings.job_max_attempts)
    match.status, match.status_detail = "queued", None
    return run


def waits_for_court(run: ProcessingRun | None) -> bool:
    return run is not None and ((run.manifest or {}).get("stages") or {}).get("players", {}).get("status") == "waiting"


def track_if_court_ready(db: Session, match: Match, settings: Settings, requested_by: str | None) -> ProcessingRun | None:
    """Queue the player tracking that was held back, once the match has a court it can use. None when there is nothing to do."""
    db.flush()
    runs = list(db.execute(select(ProcessingRun).where(ProcessingRun.match_id == match.id).order_by(ProcessingRun.created_at.desc())).scalars())
    if not runs or not waits_for_court(runs[0]) or runs[0].status in ("queued", "processing") or analytics.trusted_homography(db, match) is None:
        return None
    asset = db.get(Asset, runs[0].asset_id) if runs[0].asset_id else None
    return new_run(db, match, asset, settings, requested_by) if asset is not None else None


def decimate(points: list, hz: float) -> list:
    """Keep at most `hz` points per second (the first point in each time bucket)."""
    out, last_bucket = [], None
    for p in points:
        bucket = int(p[0] * hz / 1000.0)
        if bucket != last_bucket:
            out.append(p)
            last_bucket = bucket
    return out


def _iou(a: list, b: list) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inherit_identities(new_tracks: list[dict], old_tracks: list[Track]) -> dict[str, str]:
    """Carry a coach's own player names over to re-tracked output by box overlap. new label -> match player id.

    Only names a person gave are carried; automatic names are worked out again from them afterwards
    (`naming.name_tracks`). One player can inherit several new tracks (the tracker splits people)."""
    out: dict[str, str] = {}
    olds = [(t.match_player_id, {int(p[0] // 100): p[1:5] for p in t.points}) for t in old_tracks
            if t.match_player_id and t.assigned_by == "person"]
    for track in new_tracks:
        mine = {int(p[0] // 100): p[1:5] for p in track["points"]}
        best, best_score = None, 0.5
        for player_id, theirs in olds:
            common = mine.keys() & theirs.keys()
            if len(common) < 5:
                continue
            score = float(np.mean([_iou(mine[k], theirs[k]) for k in common]))
            if score > best_score:
                best, best_score = player_id, score
        if best:
            out[track["track_id"]] = best
    return out


class _Progress:
    """Writes stage and progress to the run row and keeps the job's heartbeat fresh, at most every 2 s."""

    def __init__(self, db: Session, run: ProcessingRun, job: Job):
        self.db, self.run, self.job, self.last = db, run, job, 0.0

    def __call__(self, stage: str, fraction: float, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < 2.0:
            return
        self.last = now
        self.run.stage = stage
        index = STAGES.index(stage) if stage in STAGES else 0
        self.run.progress = round(min(0.99, (index + max(0.0, min(1.0, fraction))) / len(STAGES)), 3)
        self.db.commit()
        jobs.heartbeat(self.db, self.job)


def _record(run: ProcessingRun, name: str, status: str, detail: str = "", seconds: float = 0.0, warnings: list | None = None,
            **extra) -> None:
    manifest = dict(run.manifest or {})
    stages = dict(manifest.get("stages", {}))
    stages[name] = {"status": status, "detail": detail, "seconds": round(seconds, 2), "warnings": warnings or [],
                    "finished_at": utcnow().replace(microsecond=0).isoformat() + "Z", **extra}
    manifest["stages"] = stages
    run.manifest = manifest


def _store_perception(db: Session, ctx: WorkerContext, match: Match, run: ProcessingRun, result: dict, duration_ms: int) -> None:
    # --- calibration from the court model (never replaces a manual one) ---
    cal = result.get("calibration")
    has_manual = db.execute(select(Calibration.id).where(Calibration.match_id == match.id, Calibration.source == "manual",
                                                         Calibration.is_active.is_(True))).first() is not None
    if cal and not has_manual and result.get("video"):
        w, h = result["video"]["width"], result["video"]["height"]
        try:
            fitted = calib.fit(cal["landmarks"], w, h)
        except calib.CalibrationError as exc:
            result["stages"]["calibration"] = {**result["stages"]["calibration"], "status": "failed", "detail": str(exc)}
        else:
            for old in db.execute(select(Calibration).where(Calibration.match_id == match.id, Calibration.is_active.is_(True))).scalars():
                old.is_active = False
            db.add(Calibration(match_id=match.id, run_id=run.id, source="model", landmarks=cal["landmarks"],
                               homography=fitted["homography"], image_width=w, image_height=h, frame_ms=cal.get("frame_ms"),
                               n_points=fitted["n_points"], mean_px=fitted["mean_px"], max_px=fitted["max_px"],
                               mean_m=fitted["mean_m"], quality=fitted["quality"], is_active=True))

    # --- player tracks ---
    if result["stages"]["players"]["status"] == "done":
        old_tracks = list(db.execute(select(Track).where(Track.match_id == match.id).options(undefer(Track.points))).scalars())
        inherited = inherit_identities(result["tracks"], old_tracks)
        old_to_player = {t.id: t.match_player_id for t in old_tracks}
        # Events that pointed at an old track keep their hitter through the player assignment.
        for event in db.execute(select(Event).where(Event.match_id == match.id, Event.actor_track_id.is_not(None))).scalars():
            if event.actor_player_id is None and old_to_player.get(event.actor_track_id):
                event.actor_player_id = old_to_player[event.actor_track_id]
        db.execute(delete(Track).where(Track.match_id == match.id))
        for track in result["tracks"]:
            points = decimate(track["points"], UI_TRACK_HZ)
            if not points:
                continue
            span = max(1, duration_ms)
            covered = len({int(p[0] // 100) for p in track["points"]}) * 100
            heir = inherited.get(track["track_id"])
            db.add(Track(match_id=match.id, run_id=run.id, label=str(track["track_id"]), match_player_id=heir,
                         assigned_by="person" if heir else None,
                         start_ms=int(points[0][0]), end_ms=int(points[-1][0]), n_points=len(points),
                         mean_confidence=round(float(np.mean([p[5] for p in track["points"]])), 3),
                         coverage=round(min(1.0, covered / span), 3), model_version=track["model_version"],
                         points=[[int(p[0]), *(round(float(v), 1) for v in p[1:5]), round(float(p[5]), 3)] for p in points],
                         appearance=track.get("appearance")))
        db.flush()

    # --- ball ---
    if result["stages"]["ball"]["status"] == "done" and result.get("ball"):
        db.execute(delete(BallTrack).where(BallTrack.match_id == match.id))
        pts = result["ball"]["points"]
        frames = max(1, (result.get("video") or {}).get("frame_count") or len(pts))
        db.add(BallTrack(match_id=match.id, run_id=run.id, n_points=len(pts), visible_share=round(min(1.0, len(pts) / frames), 3),
                         model_version=result["ball"]["model_version"],
                         points=[[int(p[0]), round(float(p[1]), 1), round(float(p[2]), 1), round(float(p[3]), 3)] for p in pts]))

    # --- rallies and shot events: replace untouched model candidates, keep everything a person touched ---
    touched = {c.object_id for c in db.execute(select(Correction).where(Correction.match_id == match.id)).scalars()}

    def replaceable(row) -> bool:
        return row.provenance == "model_candidate" and row.id not in touched and row.annotation_status != "verified"

    if result["stages"]["rallies"]["status"] == "done":
        kept = []
        for rally in db.execute(select(Rally).where(Rally.match_id == match.id)).scalars():
            if replaceable(rally):
                db.delete(rally)
            elif not rally.deleted:
                kept.append(rally)
        db.flush()
        for r in result["rallies"]:
            if any(k.start_ms < r["end_ms"] and r["start_ms"] < k.end_ms for k in kept):
                continue   # a coach already owns this stretch of the match
            conf = float(r.get("confidence", 0.5))
            db.add(Rally(match_id=match.id, run_id=run.id, start_ms=int(r["start_ms"]), end_ms=int(r["end_ms"]), confidence=conf,
                         provenance="model_candidate", model_version=r.get("model_version"), tags=list(r.get("tags") or []),
                         annotation_status="needs_review" if conf < REVIEW_BELOW else "unreviewed",
                         original={"start_ms": int(r["start_ms"]), "end_ms": int(r["end_ms"])}))
        db.flush()

    if result["stages"]["shots"]["status"] == "done":
        kept_times = []
        for event in db.execute(select(Event).where(Event.match_id == match.id, Event.event_type == "shot")).scalars():
            if replaceable(event):
                db.delete(event)
            elif not event.deleted:
                kept_times.append(event.timestamp_ms)
        db.flush()
        rallies = list(db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False))).scalars())
        track_ids = {t.label: t.id for t in db.execute(select(Track).where(Track.match_id == match.id)).scalars()}
        for e in result["events"]:
            t = int(e["timestamp_ms"])
            if any(abs(t - k) <= 150 for k in kept_times):
                continue   # a verified or corrected shot already sits here
            rally = next((r for r in rallies if r.start_ms <= t <= r.end_ms), None)
            conf = float(e.get("confidence", 0.5))
            cls = e.get("shot_class") or "unknown"
            actor = track_ids.get(str(e.get("actor_track_id"))) if e.get("actor_track_id") is not None else None
            db.add(Event(match_id=match.id, run_id=run.id, rally_id=rally.id if rally else None, timestamp_ms=t, event_type="shot",
                         actor_track_id=actor, shot_class=cls, image_xy=e.get("image_xy"), court_xy_m=e.get("court_xy_m"),
                         confidence=conf, provenance="model_candidate", model_version=e.get("model_version") or "unknown",
                         annotation_status="needs_review" if conf < REVIEW_BELOW or cls == "unknown" or actor is None else "unreviewed",
                         original={"shot_class": cls, "timestamp_ms": t, "actor_track_label": e.get("actor_track_id")},
                         clip_start_ms=max(0, t - 1500), clip_end_ms=t + 1500))
    if result["stages"]["rallies"]["status"] == "done" or result["stages"]["shots"]["status"] == "done":
        attach_events(db, match.id)   # shots a person kept still belong to whichever rally now covers them
        db.flush()
        naming.refresh_rally_inferences(db, match)   # serve and return by order; hitters follow once players are named

    # --- names: when the coach had named every player, name the new tracks (and serves / returns) again ---
    if result["stages"]["players"]["status"] == "done":
        db.flush()
        try:
            naming.name_tracks(db, match, None)
        except naming.NamingError:
            pass   # nothing named yet, or the coach's names need attention; the dashboard asks for them

    # --- full-rate artifacts go to object storage ---
    for name, path in (result.get("files") or {}).items():
        path = Path(path)
        if not path.is_file():
            continue
        key = artifact_key(match.workspace_id, match.id, run.id, name)
        ctx.storage.put_file(key, path)
        db.add(Asset(workspace_id=match.workspace_id, match_id=match.id, kind="artifact", name=name, storage_key=key,
                     filename=name, size_bytes=path.stat().st_size, status="validated"))


def _summary(stages: dict, quality_warnings: list[str], calibrated: bool, camera_moves: bool = False,
             court_found: bool = False) -> tuple[str, str]:
    """Final run status and the sentence the dashboard shows next to it."""
    finished = [s for s in PERCEPTION_STAGES if stages.get(s, {}).get("status") == "done"]
    # "proposed": an untrained stand-in found candidates (e.g. rallies from paddle sounds) that a person must check
    proposed = [s for s in finished if stages[s].get("proposed")]
    done = [s for s in finished if s not in proposed]
    waiting = stages.get("players", {}).get("status") == "waiting"
    missing = [s for s in PERCEPTION_STAGES if s not in finished and not (s == "calibration" and (calibrated or camera_moves or waiting))
               and not (s == "players" and waiting)]
    if not missing and not proposed and not quality_warnings and not waiting:
        return "completed", "All stages completed."
    parts = []
    names = {"calibration": "court calibration", "players": "player tracking", "ball": "ball tracking",
             "rallies": "rally detection", "shots": "shot detection"}
    if waiting:
        parts.append("Players are not followed yet: the camera seems to move, so a marked court would not fit every frame. In Setup, say so if it "
                     "stayed still, or follow players without the court." if camera_moves else
                     "Players are not followed yet: the marked court does not fit well enough. Mark it again in Setup." if calibrated else
                     "Players are not followed yet: a court was found from its lines. Check it in Setup and tracking starts when you save it." if court_found else
                     "Players are not followed yet: mark the court in Setup and tracking starts when you save it.")
    if done or calibrated:
        ready = [names[s] for s in done] + (["court calibration"] if calibrated and "calibration" not in done else [])
        parts.append("Done: " + ", ".join(dict.fromkeys(ready)) + ".")
    if proposed:
        parts.append("Proposed from paddle sounds, to check in Rallies: " + " and ".join(
            {"rallies": "rallies", "shots": "shot times"}.get(s, names[s]) for s in proposed) + ".")
    if missing:
        hint = ("Name each player once in Setup; the other tracks, serves and returns follow." if proposed else
                "Tag rallies and shots by hand in the review workspace." if camera_moves or calibrated or waiting else
                "Calibrate the court and tag rallies and shots by hand in the review workspace.")
        parts.append("Not done automatically: " + ", ".join(names[s] for s in missing) + ". " + hint)
    if quality_warnings:
        parts.append("Footage warnings: " + " ".join(quality_warnings))
    return "partial", " ".join(parts)


def process(ctx: WorkerContext, db: Session, job: Job) -> None:
    """Run every stage for the job's run. Unexpected errors propagate so the worker can retry."""
    run = db.get(ProcessingRun, job.run_id)
    if run is None:
        return
    match = db.get(Match, run.match_id)
    asset = db.get(Asset, run.asset_id) if run.asset_id else None
    if match is None or match.status == "deleted" or asset is None:
        run.status, run.error, run.finished_at = "cancelled", "match or source video no longer exists", utcnow()
        db.commit()
        return

    started = time.monotonic()
    run.status, run.started_at, run.error = "processing", run.started_at or utcnow(), None
    run.manifest = {**(run.manifest or {}), "pipeline_version": PIPELINE_VERSION, "api_version": __version__,
                    "metric_version": glossary.metric_version(), "config_hash": run.config_hash, "attempt": job.attempts,
                    "host": {"python": platform.python_version(), "platform": platform.platform()}}
    match.status = "processing"
    db.commit()
    progress = _Progress(db, run, job)
    work_dir = Path(ctx.settings.work_dir) / run.id
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        with ctx.storage.local_copy(asset.storage_key, work_dir) as video_path:
            # 1. ingest: integrity hash + container facts
            progress("ingest", 0.0, force=True)
            t0 = time.monotonic()
            try:
                info = video.probe(video_path, ctx.settings.max_duration_s)
            except video.VideoError as exc:
                asset.status = "rejected"
                _record(run, "ingest", "failed", str(exc), time.monotonic() - t0)
                raise PermanentFailure(str(exc)) from exc
            if not asset.sha256:
                asset.sha256 = sha256_file(video_path)
            asset.size_bytes = asset.size_bytes or video_path.stat().st_size
            asset.width, asset.height, asset.fps = info["width"], info["height"], info["fps"]
            asset.frame_count, asset.duration_ms, asset.codec = info["frame_count"], info["duration_ms"], info["codec"]
            asset.status, asset.warnings = "validated", info["warnings"]
            run.input_sha256 = asset.sha256
            run.manifest = {**run.manifest, "input": {"clip_ms": list(match.clip) if match.clip else None, "asset_id": asset.id, "sha256": asset.sha256, "filename": asset.filename,
                                                      "size_bytes": asset.size_bytes, **{k: info[k] for k in
                                                                                         ("width", "height", "fps", "frame_count", "duration_ms", "codec")}}}
            _record(run, "ingest", "done", f"{info['width']}x{info['height']} at {info['fps']:g} fps, {info['duration_ms'] / 1000:.0f} s",
                    time.monotonic() - t0, info["warnings"])
            db.commit()

            # 2. footage quality
            progress("quality", 0.0, force=True)
            t0 = time.monotonic()
            if match.clip and match.clip[0] >= info["duration_ms"]:
                raise PermanentFailure("This part starts after the end of its video.")
            part = {"window": match.clip} if match.clip else {}
            quality = video.assess_quality(video_path, lambda f: progress("quality", f), **part)
            match.camera_moved = quality["camera"]["moved"] if quality.get("camera") else None
            if match.camera_moved and match.camera_still:      # a person looked and says it did not
                quality["warnings"] = [w for w in quality["warnings"] if w != video.CAMERA_MOVES]
            manual = analytics.active_calibration(db, match.id)
            if manual is not None and manual.homography:
                quality["court"] = video.court_in_frame(manual.homography, info["width"], info["height"])
                if not quality["court"]["full_court_visible"] and match.view == "full" and not match.camera_unsteady:
                    quality["warnings"].append("Part of the court is outside the frame; positions near the missing corner are unreliable.")
            _record(run, "quality", "done", f"{quality['samples']} frames sampled", time.monotonic() - t0, quality["warnings"],
                    **{k: v for k, v in quality.items() if k not in {"warnings", "samples"}})
            db.commit()

            # 3. perception (court model, players, ball, rallies, shots)
            progress("calibration", 0.0, force=True)
            homography = analytics.trusted_homography(db, match)      # None when the camera moves: it would drop real players as "off court"
            hold = {"wait_for_court": True} if homography is None and not run.manifest.get("without_court") else {}
            result = ctx.perception(video_path, models_file=ctx.settings.models_file, homography=homography, out_dir=work_dir / "out",
                                    device=ctx.settings.device, progress=progress, max_players=max(1, len(match.players_in_view)),
                                    singles=match.format == "singles", **part, **hold)
            if match.camera_unsteady:
                stages = result["stages"]
                stages["calibration"].update(status="skipped", detail="not used: the camera moves, so a court marked on one frame does not fit the others")
                if stages["players"].get("warnings"):
                    stages["players"]["warnings"] = ["The camera moves, so people beside the court could not be told apart by position. "
                                                     "Leave their tracks unnamed."]
            clip_start, clip_end = match.clip or (0, None)
            _store_perception(db, ctx, match, run, result, min(clip_end or info["duration_ms"], info["duration_ms"]) - clip_start)
            versions = {}
            for name in PERCEPTION_STAGES:
                stage = result["stages"][name]
                _record(run, name, stage["status"], stage.get("detail", ""), stage.get("seconds", 0.0), warnings=stage.get("warnings"), model_version=stage.get("model_version"))
                if stage.get("model_version"):
                    versions[name] = stage["model_version"]
            run.model_versions = versions
            run.gpu_seconds = float(result.get("gpu_seconds") or 0.0)
            run.manifest = {**run.manifest, "device": result.get("device", "cpu"), "model_versions": versions}
            if result.get("court_suggestion"):
                run.manifest = {**run.manifest, "court_suggestion": {**result["court_suggestion"], "image_width": result["video"]["width"],
                                                                     "image_height": result["video"]["height"]}}
            db.commit()

            # 4. analytics
            progress("analytics", 0.0, force=True)
            t0 = time.monotonic()
            snapshot = analytics.recompute(db, match)
            _record(run, "analytics", "done", f"{snapshot.values['sample']['rallies']} rallies, {snapshot.values['sample']['shots']} shots",
                    time.monotonic() - t0, metric_version=snapshot.metric_version)

        calibrated = analytics.active_calibration(db, match.id) is not None and not match.camera_unsteady
        status, detail = _summary(run.manifest["stages"], quality["warnings"] + info["warnings"], calibrated, match.camera_unsteady,
                                  bool(run.manifest.get("court_suggestion")))
        run.status, run.stage, run.progress, run.finished_at = status, None, 1.0, utcnow()
        run.compute_seconds = round(time.monotonic() - started, 2)
        match.status, match.status_detail = status, detail
        audit(db, workspace_id=match.workspace_id, actor_id=None, action="run.finished", object_type="processing_run", object_id=run.id,
              detail={"status": status, "seconds": run.compute_seconds}, match_id=match.id)
        track_if_court_ready(db, match, ctx.settings, run.requested_by)      # the court was marked while this was running
        db.commit()
    except PermanentFailure as exc:
        mark_failed(db, run.id, str(exc))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def mark_failed(db: Session, run_id: str, message: str) -> None:
    db.rollback()
    run = db.get(ProcessingRun, run_id)
    if run is None:
        return
    run.status, run.error, run.finished_at, run.stage = "failed", message[:2000], utcnow(), None
    match = db.get(Match, run.match_id)
    if match is not None and match.status != "deleted":
        match.status, match.status_detail = "failed", message[:500]
        audit(db, workspace_id=match.workspace_id, actor_id=None, action="run.failed", object_type="processing_run", object_id=run.id,
              detail={"error": message[:500]}, match_id=match.id)
    db.commit()


def mark_retrying(db: Session, run_id: str, message: str) -> None:
    db.rollback()
    run = db.get(ProcessingRun, run_id)
    if run is None:
        return
    run.status, run.error, run.stage = "queued", message[:2000], None
    match = db.get(Match, run.match_id)
    if match is not None and match.status != "deleted":
        match.status, match.status_detail = "queued", "Retrying after an error: " + message[:300]
    db.commit()
