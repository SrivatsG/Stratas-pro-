"""Demo workspace with simulated sample matches (always flagged `is_sample`).

The demo sign-in comes from PB_DEMO_EMAIL / PB_DEMO_PASSWORD, falling back to the values in
apps/api/.env.example, so no credential lives in source code.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import PIPELINE_VERSION, calibration as calib
from .analytics import glossary, service as analytics
from .config import API_ROOT
from .db import utcnow
from .deletion import delete_match_data
from .deps import audit
from .models import (Asset, Calibration, Correction, Event, Insight, Match, MatchPlayer, Membership, Player, ProcessingRun, Rally, Track,
                     User, Workspace)
from .security import hash_password
from .simulate import IMAGE_H, IMAGE_W, SIM_VERSION, SimMatch, landmarks_px, render_video, simulate
from .storage import Storage, sha256_file, source_key

DEMO_WORKSPACE = "Demo workspace"


def _example_env() -> dict[str, str]:
    path = API_ROOT / ".env.example"
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                out[key.strip()] = value.strip()
    return out


def demo_credentials() -> tuple[str, str]:
    example = _example_env()
    email = os.environ.get("PB_DEMO_EMAIL") or example.get("PB_DEMO_EMAIL", "")
    password = os.environ.get("PB_DEMO_PASSWORD") or example.get("PB_DEMO_PASSWORD", "")
    if not email or not password:
        raise RuntimeError("Set PB_DEMO_EMAIL and PB_DEMO_PASSWORD (see apps/api/.env.example) before seeding the demo workspace")
    return email.lower(), password


def insert_sim_match(db: Session, workspace_id: str, user_id: str | None, sim: SimMatch, *, event: str, date: str, us: list[Player],
                     them: list[Player], seed: int, status: str = "completed", review_share: float = 0.06) -> Match:
    """Store a simulated match exactly as the pipeline would store a processed one."""
    rng = random.Random(seed * 7919)
    match = Match(workspace_id=workspace_id, event=event, date=date, format="doubles", camera_profile="fixed_elevated", court="Sample court",
                  score=sim.score, rights_status="authorised", rights_confirmed_by=user_id, rights_confirmed_at=utcnow(), status=status,
                  status_detail="Sample data from the built-in simulator, not a real match.", is_sample=True, created_by=user_id)
    db.add(match)
    db.flush()
    slots: list[MatchPlayer] = []
    for team, people in (("us", us), ("them", them)):
        for position, player in enumerate(people):
            mp = MatchPlayer(match_id=match.id, team=team, position=position, player_id=player.id, name=player.name)
            db.add(mp)
            slots.append(mp)
    run = ProcessingRun(match_id=match.id, status=status, pipeline_version=PIPELINE_VERSION, progress=1.0,
                        model_versions={name: SIM_VERSION for name in ("players", "rallies", "shots")}, config_hash="sample",
                        started_at=utcnow(), finished_at=utcnow(),
                        manifest={"pipeline_version": PIPELINE_VERSION, "metric_version": glossary.metric_version(), "sample": True,
                                  "stages": {name: {"status": "done", "detail": "simulated sample data", "seconds": 0.0, "warnings": []}
                                             for name in ("ingest", "quality", "calibration", "players", "rallies", "shots", "analytics")}
                                  | {"ball": {"status": "skipped", "detail": "no ball model in the sample", "seconds": 0.0, "warnings": []}}})
    db.add(run)
    db.flush()

    fitted = calib.fit(landmarks_px(), IMAGE_W, IMAGE_H)
    db.add(Calibration(match_id=match.id, run_id=run.id, source="manual", landmarks=landmarks_px(), homography=fitted["homography"],
                       image_width=IMAGE_W, image_height=IMAGE_H, frame_ms=0, n_points=fitted["n_points"], mean_px=fitted["mean_px"],
                       max_px=fitted["max_px"], mean_m=fitted["mean_m"], quality=fitted["quality"], is_active=True, created_by=user_id))
    tracks: list[Track] = []
    for index, mp in enumerate(slots):
        points = sim.boxes(index)
        if index == 3:   # one player is hidden now and then, as on real footage
            points = [p for p in points if (p[0] // 1000) % 47 not in (11, 12)]
        track = Track(match_id=match.id, run_id=run.id, label=str(index + 1), match_player_id=mp.id, start_ms=points[0][0],
                      end_ms=points[-1][0], n_points=len(points), mean_confidence=0.9,
                      coverage=round(len(points) / len(sim.t_ms), 3), model_version=SIM_VERSION, points=points)
        db.add(track)
        tracks.append(track)
    db.flush()

    corrected: list[tuple[Event, str]] = []
    for rally_index, r in enumerate(sim.rallies):
        unsure = rng.random() < review_share
        rally = Rally(match_id=match.id, run_id=run.id, start_ms=r.start_ms, end_ms=r.end_ms, game=r.game,
                      winner=None if unsure else r.winner, ended_by="unknown" if unsure else r.ended_by,
                      confidence=round(rng.uniform(0.5, 0.68), 2) if unsure else round(rng.uniform(0.82, 0.98), 2),
                      provenance="model_candidate" if unsure else "coach_verified",
                      annotation_status="needs_review" if unsure else "verified", model_version=SIM_VERSION,
                      original={"start_ms": r.start_ms, "end_ms": r.end_ms})
        db.add(rally)
        db.flush()
        for shot_index, shot in enumerate(r.shots):
            roll = rng.random()
            cls, conf, status_, actor_track = shot.cls, round(min(0.99, max(0.55, rng.gauss(0.86, 0.07))), 2), "unreviewed", tracks[shot.player].id
            provenance = "model_candidate"
            if shot_index < 2:
                conf, provenance, status_ = round(rng.uniform(0.93, 0.99), 2), "coach_verified", "verified"
            elif roll < 0.05:
                cls, conf, status_ = "unknown", round(rng.uniform(0.2, 0.45), 2), "needs_review"
            elif roll < 0.09:
                conf, status_, actor_track = round(rng.uniform(0.45, 0.68), 2), "needs_review", None
            event_row = Event(match_id=match.id, rally_id=rally.id, run_id=run.id, timestamp_ms=shot.t_ms, event_type="shot",
                              actor_track_id=actor_track, shot_class=cls, confidence=conf, provenance=provenance, model_version=SIM_VERSION,
                              annotation_status=status_, original={"shot_class": cls, "timestamp_ms": shot.t_ms},
                              clip_start_ms=max(0, shot.t_ms - 1500), clip_end_ms=shot.t_ms + 1500)
            db.add(event_row)
            if cls == "unknown" and rally_index < 12 and len(corrected) < 3 and user_id:
                corrected.append((event_row, shot.cls))
    db.flush()
    for event_row, true_cls in corrected:   # a coach has already fixed a few, so the correction trail is not empty
        db.add(Correction(workspace_id=workspace_id, match_id=match.id, object_type="shot_event", object_id=event_row.id, field="shot_class",
                          original_value=json.dumps("unknown"), corrected_value=json.dumps(true_cls), user_id=user_id,
                          guideline_version="handbook-0.1", reason="Clear on the replay"))
        event_row.shot_class, event_row.provenance, event_row.annotation_status = true_cls, "coach_corrected", "verified"
    audit(db, workspace_id=workspace_id, actor_id=user_id, action="match.created", object_type="match", object_id=match.id, match_id=match.id,
          detail={"sample": True})
    analytics.recompute(db, match)
    return match


def attach_video(db: Session, storage: Storage, match: Match, sim: SimMatch, user_id: str | None) -> Asset | None:
    """Render the simulated match as footage and store it as the match's source video."""
    with tempfile.TemporaryDirectory() as tmp:
        for suffix in (".mp4", ".webm"):
            path = Path(tmp) / f"sample{suffix}"
            try:
                info = render_video(sim, path, fps=15, size=(IMAGE_W, IMAGE_H))   # same pixel frame as the simulated tracks
            except RuntimeError:
                continue
            if info["codec"] == "mp4v":   # browsers cannot play it; try the next container
                continue
            asset = Asset(workspace_id=match.workspace_id, match_id=match.id, kind="source_video", filename=f"synthetic-sample{suffix}",
                          content_type="video/mp4" if suffix == ".mp4" else "video/webm", size_bytes=path.stat().st_size,
                          sha256=sha256_file(path), duration_ms=sim.duration_ms, fps=float(info["fps"]), width=info["width"],
                          height=info["height"], frame_count=info["frames"], codec=info["codec"].lower(), status="validated",
                          created_by=user_id, storage_key="pending")
            db.add(asset)
            db.flush()
            asset.storage_key = source_key(match.workspace_id, match.id, asset.id, asset.filename)
            storage.put_file(asset.storage_key, path)
            return asset
    return None


def seed_demo(db: Session, storage: Storage, with_video: bool = True, reset: bool = False) -> dict:
    email, password = demo_credentials()
    user = db.execute(select(User).where(User.email == email)).scalar_one_or_none()
    if user is None:
        user = User(email=email, name="Demo Coach", password_hash=hash_password(password))
        db.add(user)
        db.flush()
    else:
        user.password_hash = hash_password(password)
    workspace = db.execute(select(Workspace).where(Workspace.owner_id == user.id, Workspace.name == DEMO_WORKSPACE)).scalar_one_or_none()
    if workspace is None:
        workspace = Workspace(name=DEMO_WORKSPACE, owner_id=user.id)
        db.add(workspace)
        db.flush()
        db.add(Membership(workspace_id=workspace.id, user_id=user.id, role="owner"))
    existing = list(db.execute(select(Match).where(Match.workspace_id == workspace.id, Match.is_sample.is_(True), Match.status != "deleted")).scalars())
    if existing and not reset:
        db.commit()
        return {"email": email, "workspace_id": workspace.id, "matches": len(existing), "created": False}
    for match in existing:
        delete_match_data(db, storage, match, user.id, "demo reset")

    def roster(name: str, own: bool, hand: str = "R", tier: int | None = None) -> Player:
        player = db.execute(select(Player).where(Player.workspace_id == workspace.id, Player.name == name)).scalar_one_or_none()
        if player is None:
            player = Player(workspace_id=workspace.id, name=name, is_own=own, handedness=hand, tier=tier)
            db.add(player)
            db.flush()
        return player

    us = [roster("Alex Jensen", True, "R", 2), roster("Maya Rivera", True, "R", 2)]
    chen_park = [roster("Chris Chen", False), roster("Leah Park", False, "L")]
    santos_wells = [roster("Dana Santos", False), roster("Robin Wells", False)]

    plans = [
        # seed, event, date, opponents, simulator options, status, has video
        (41, "Sample clip · synthetic footage", "2026-11-02", chen_park, {"points_to_win": 7, "best_of": 1, "gap_s": (4.0, 6.0)}, "completed", True),
        (17, "Sample Open · final", "2026-10-18", chen_park, {"third_drop": (0.62, 0.45)}, "completed", False),
        (23, "Sample Open · semi-final", "2026-10-17", santos_wells, {"third_drop": (0.6, 0.7), "us_skill": 0.0}, "partial", False),
        (29, "Sample Club Series", "2026-10-04", chen_park, {"third_drop": (0.58, 0.42), "us_skill": 0.05}, "completed", False),
    ]
    created = 0
    for seed, event, date, them, options, status, video in plans:
        sim = simulate(seed, **options)
        match = insert_sim_match(db, workspace.id, user.id, sim, event=event, date=date, us=us, them=them, seed=seed, status=status)
        if status == "partial":
            match.status_detail = ("Sample data. Done: player tracking, rally detection. Some rallies and shots are waiting for review.")
        if video and with_video:
            attach_video(db, storage, match, sim, user.id)
        created += 1
    first = db.execute(select(Insight).join(Match, Match.id == Insight.match_id)
                       .where(Match.workspace_id == workspace.id, Insight.status == "active").order_by(Insight.created_at)).scalars().first()
    if first is not None:
        first.coach_note = "Worth a look in Thursday's session: work on the third-shot drop and moving up together."
    db.commit()
    return {"email": email, "workspace_id": workspace.id, "matches": created, "created": True}
