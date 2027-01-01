"""Bridge between the database and the pure analytics code: load a match, recompute, store."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from pbml import court
from sqlalchemy import select, update
from sqlalchemy.orm import Session, undefer

from ..models import Calibration, Event, Insight, Match, MetricSnapshot, Rally, Track
from ..serving import guessed_winner
from . import glossary, insights
from .engine import MatchData, PlayerRef, RallyRec, ShotRec, compute

USABLE_CALIBRATION = {"good", "fair"}
PAST_NET_M = 0.5          # one-sided footage: positions further than this past the net are left out


def active_calibration(db: Session, match_id: str) -> Calibration | None:
    return db.execute(select(Calibration).where(Calibration.match_id == match_id, Calibration.is_active.is_(True))
                      .order_by(Calibration.created_at.desc())).scalars().first()


def trusted_homography(db: Session, match: Match) -> list | None:
    """The court mapping, when positions computed from it can be believed: a usable fit and a camera that stayed still."""
    cal = active_calibration(db, match.id)
    usable = cal is not None and cal.homography and cal.quality in USABLE_CALIBRATION and not match.camera_unsteady
    return cal.homography if usable else None


def track_court_points(points: list, homography: list) -> np.ndarray:
    """[[t, x1, y1, x2, y2, conf], ...] -> (N, 3) [t_ms, x_m, y_m], using the bottom centre of each box."""
    if not points:
        return np.zeros((0, 3))
    arr = np.asarray(points, dtype=np.float64)
    feet = np.stack([(arr[:, 1] + arr[:, 3]) / 2, arr[:, 4]], axis=1)
    xy = court.image_to_court(np.asarray(homography, dtype=np.float64), feet)
    return np.concatenate([arr[:, :1], xy], axis=1)


def load_match_data(db: Session, match: Match) -> MatchData:
    players = [PlayerRef(id=p.id, name=p.name, team=p.team, position=p.position, roster_id=p.player_id) for p in match.players]
    in_view = {p.id for p in match.players_in_view}
    rallies = [RallyRec(id=r.id, start_ms=r.start_ms, end_ms=r.end_ms, winner=None if guessed_winner(r) else r.winner, ended_by=r.ended_by, game=r.game,
                        confidence=r.confidence, provenance=r.provenance, annotation_status=r.annotation_status, tags=list(r.tags or []))
               for r in db.execute(select(Rally).where(Rally.match_id == match.id, Rally.deleted.is_(False))).scalars()]

    tracks = list(db.execute(select(Track).where(Track.match_id == match.id).options(undefer(Track.points))).scalars())
    player_of_track = {t.id: t.match_player_id for t in tracks}
    shots = []
    for e in db.execute(select(Event).where(Event.match_id == match.id, Event.deleted.is_(False), Event.event_type == "shot")).scalars():
        hitter = e.actor_player_id or player_of_track.get(e.actor_track_id or "")
        shots.append(ShotRec(id=e.id, t_ms=e.timestamp_ms, shot_class=e.shot_class or "unknown", rally_id=e.rally_id, player_id=hitter,
                             court_xy=tuple(e.court_xy_m) if e.court_xy_m and not match.camera_unsteady else None, confidence=e.confidence, provenance=e.provenance,
                             annotation_status=e.annotation_status))

    calibration = active_calibration(db, match.id)
    quality = calibration.quality if calibration else "none"
    positions: dict[str, np.ndarray] = {}
    assigned = [t for t in tracks if t.match_player_id]
    homography = trusted_homography(db, match)
    if homography is not None:
        parts: dict[str, list[np.ndarray]] = defaultdict(list)
        for t in assigned:
            parts[t.match_player_id].append(track_court_points(t.points, homography))
        for pid, chunks in parts.items():
            merged = np.concatenate(chunks)
            if match.view == "one_side":      # only the near half was marked: past the net the fit is a guess
                merged = merged[merged[:, 2] <= court.NET_Y_M + PAST_NET_M]
                if len(merged) == 0:
                    continue
            positions[pid] = merged[np.argsort(merged[:, 0], kind="stable")]
    coverage = round(float(np.mean([t.coverage for t in assigned])), 3) if assigned else None
    return MatchData(players=players, rallies=rallies, shots=shots, positions=positions, calibration_quality=quality,
                     track_coverage=coverage, singles=match.format == "singles", camera_moved=match.camera_unsteady,
                     teams_out_of_view={t for t in ("us", "them") if not any(p.team == t and p.id in in_view for p in match.players)})


def recompute(db: Session, match: Match) -> MetricSnapshot:
    """Recompute metrics and insights for a match inside the caller's transaction."""
    db.flush()
    data = load_match_data(db, match)
    values, facts = compute(data)
    db.execute(update(MetricSnapshot).where(MetricSnapshot.match_id == match.id, MetricSnapshot.is_current.is_(True))
               .values(is_current=False))
    snapshot = MetricSnapshot(match_id=match.id, metric_version=glossary.metric_version(), values=values, is_current=True)
    db.add(snapshot)
    db.flush()

    # Insights keep their identity per rule, so coach notes and feedback survive a recompute.
    existing = {i.key: i for i in db.execute(select(Insight).where(Insight.match_id == match.id)).scalars()}
    fresh = {i["key"]: i for i in insights.generate(data, facts)}
    for key, row in existing.items():
        if key not in fresh and row.status == "active":
            row.status = "stale"
    for key, payload in fresh.items():
        row = existing.get(key)
        if row is None:
            db.add(Insight(match_id=match.id, snapshot_id=snapshot.id, status="active", **payload))
            continue
        for name, value in payload.items():
            setattr(row, name, value)
        row.snapshot_id = snapshot.id
        if row.status == "stale":
            row.status = "active"
    # Keep the two most recent snapshots; older ones are superseded by definition.
    old = db.execute(select(MetricSnapshot).where(MetricSnapshot.match_id == match.id, MetricSnapshot.is_current.is_(False))
                     .order_by(MetricSnapshot.created_at.desc()).offset(1)).scalars().all()
    for row in old:
        db.delete(row)
    return snapshot


def current_snapshot(db: Session, match: Match) -> MetricSnapshot:
    snapshot = db.execute(select(MetricSnapshot).where(MetricSnapshot.match_id == match.id, MetricSnapshot.is_current.is_(True))
                          .order_by(MetricSnapshot.created_at.desc())).scalars().first()
    if snapshot is None or snapshot.metric_version != glossary.metric_version():      # never computed, or by older rules
        snapshot = recompute(db, match)
        db.commit()
    return snapshot
