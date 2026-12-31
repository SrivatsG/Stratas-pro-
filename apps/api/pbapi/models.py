"""Database tables.

Conventions (shared with `pickleball_schemas`)
- Ids are UUID strings. Times inside a match are integer milliseconds from the start of the video.
- Court coordinates are metres: x across (-3.05 .. 3.05), y along (0 near baseline .. 13.41 far baseline).
- A model output is never overwritten: rallies and events keep the first inferred values in
  `original`, and every human change is also a row in `corrections`.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import JSON, BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, false, true
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base, utcnow

ROLES = ("owner", "coach", "analyst", "viewer")
EDIT_ROLES = {"owner", "coach", "analyst"}
ADMIN_ROLES = {"owner"}

MATCH_STATUSES = ("draft", "uploaded", "queued", "processing", "completed", "partial", "failed", "deleted")
RUN_STATUSES = ("queued", "processing", "completed", "partial", "failed", "cancelled")
SHOT_CLASSES = ("serve", "return", "dink", "drive", "drop", "volley", "lob", "overhead", "reset", "unknown")
PROVENANCES = ("model_candidate", "human_label", "coach_verified", "coach_corrected")
ANNOTATION_STATUSES = ("unreviewed", "needs_review", "verified", "rejected")
FORMATS = ("singles", "doubles", "mixed_doubles")
CAMERA_PROFILES = ("fixed_elevated", "fixed_baseline", "broadcast", "other")
VIEWS = ("full", "one_side")                 # what the camera sees of the court
TEAMS = ("us", "them")
ENDED_BY = ("winner", "error", "unknown")


def new_id() -> str:
    return str(uuid.uuid4())


def _pk() -> Mapped[str]:
    return mapped_column(String(36), primary_key=True, default=new_id)


def _created() -> Mapped[datetime]:
    return mapped_column(DateTime, default=utcnow, nullable=False)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = _pk()
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(300), nullable=False)   # a random, unusable password for Google-only accounts
    google_sub: Mapped[str | None] = mapped_column(String(255), unique=True, index=True)   # Google's id, once Google sign-in is used
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = _created()


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    id: Mapped[str] = _pk()
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = _created()
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class Workspace(Base):
    __tablename__ = "workspaces"
    id: Mapped[str] = _pk()
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False)
    retention_days: Mapped[int | None] = mapped_column(Integer)          # None = keep until deleted
    training_opt_in: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = _created()


class Membership(Base):
    __tablename__ = "memberships"
    __table_args__ = (UniqueConstraint("workspace_id", "user_id", name="uq_membership"),)
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = _created()

    user: Mapped[User] = relationship(lazy="joined")


class Player(Base):
    """A person on the workspace roster: one of our athletes or an opponent."""

    __tablename__ = "players"
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    handedness: Mapped[str | None] = mapped_column(String(1))            # R | L
    is_own: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    tier: Mapped[int | None] = mapped_column(Integer)                    # 0 Prospect .. 4 Elite
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()


class MatchGroup(Base):
    """One match filmed in several parts. Each part is a Match with its own video, court and players."""

    __tablename__ = "match_groups"
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = _created()


class Match(Base):
    __tablename__ = "matches"
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    event: Mapped[str | None] = mapped_column(String(200))
    date: Mapped[str | None] = mapped_column(String(10))                 # ISO date
    format: Mapped[str] = mapped_column(String(20), default="doubles", nullable=False)
    camera_profile: Mapped[str] = mapped_column(String(20), default="fixed_elevated", nullable=False)
    view: Mapped[str] = mapped_column(String(10), default="full", server_default="full", nullable=False)
    camera_moved: Mapped[bool | None] = mapped_column(Boolean)           # measured when processing; None = not checked yet
    camera_still: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false(), nullable=False)   # a person says it did not move
    group_id: Mapped[str | None] = mapped_column(ForeignKey("match_groups.id", ondelete="SET NULL"), index=True)   # set when this is one part of a longer match
    group_position: Mapped[int | None] = mapped_column(Integer)          # 1-based order within the group
    clip_start_ms: Mapped[int | None] = mapped_column(Integer)           # only this part of the video is the match; None = from its start
    clip_end_ms: Mapped[int | None] = mapped_column(Integer)             # None = to its end
    court: Mapped[str | None] = mapped_column(String(100))
    score: Mapped[list | None] = mapped_column(JSON)                     # [{"us": 11, "them": 7}, ...]
    rights_status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    rights_confirmed_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    rights_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(20), default="draft", nullable=False, index=True)
    status_detail: Mapped[str | None] = mapped_column(Text)
    suppressed_metrics: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    is_sample: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime)

    players: Mapped[list["MatchPlayer"]] = relationship(
        back_populates="match", cascade="all, delete-orphan", order_by="MatchPlayer.team, MatchPlayer.position", lazy="selectin")

    group: Mapped[MatchGroup | None] = relationship(lazy="joined")

    @property
    def clip(self) -> tuple[int, int | None] | None:
        """(start_ms, end_ms) of the video that belongs to this match, or None for all of it."""
        if self.clip_start_ms is None and self.clip_end_ms is None:
            return None
        return self.clip_start_ms or 0, self.clip_end_ms

    @property
    def camera_unsteady(self) -> bool:
        """The camera moved, so a court marked on one frame does not fit the others."""
        return bool(self.camera_moved) and not self.camera_still

    @property
    def players_in_view(self) -> list["MatchPlayer"]:
        """The players the camera can see: all of them, unless it films one side of the court."""
        return [p for p in self.players if self.view != "one_side" or p.in_view]


class MatchPlayer(Base):
    """One of the (up to four) people on court in a match."""

    __tablename__ = "match_players"
    __table_args__ = (UniqueConstraint("match_id", "team", "position", name="uq_match_player_slot"),)
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    team: Mapped[str] = mapped_column(String(4), nullable=False)         # us | them
    position: Mapped[int] = mapped_column(Integer, nullable=False)       # 0 | 1 within the team
    player_id: Mapped[str | None] = mapped_column(ForeignKey("players.id", ondelete="SET NULL"), index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    in_view: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true(), nullable=False)   # matters for one-sided footage only

    match: Mapped[Match] = relationship(back_populates="players")


class Asset(Base):
    __tablename__ = "assets"
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(20), default="source_video", nullable=False)   # source_video | artifact
    name: Mapped[str | None] = mapped_column(String(100))                # artifact name, e.g. tracks.jsonl
    storage_key: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(300), nullable=False)
    content_type: Mapped[str | None] = mapped_column(String(100))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    sha256: Mapped[str | None] = mapped_column(String(64))
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    fps: Mapped[float | None] = mapped_column(Float)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    frame_count: Mapped[int | None] = mapped_column(Integer)
    codec: Mapped[str | None] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)       # pending | uploaded | validated | rejected
    warnings: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = _created()


class ProcessingRun(Base):
    __tablename__ = "processing_runs"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    asset_id: Mapped[str | None] = mapped_column(ForeignKey("assets.id", ondelete="SET NULL"))
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False, index=True)
    stage: Mapped[str | None] = mapped_column(String(30))                # stage in progress
    progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    pipeline_version: Mapped[str] = mapped_column(String(50), nullable=False)
    model_versions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    config_hash: Mapped[str | None] = mapped_column(String(64))
    input_sha256: Mapped[str | None] = mapped_column(String(64))
    manifest: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    compute_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    gpu_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    requested_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = _created()
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)


class Job(Base):
    """Work queue row. The id is stable per run, so re-queueing never creates a duplicate."""

    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_pick", "status", "available_at"),)
    id: Mapped[str] = mapped_column(String(80), primary_key=True)        # f"run:{run_id}"
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    run_id: Mapped[str] = mapped_column(ForeignKey("processing_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued", nullable=False)   # queued | running | done | failed
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    locked_by: Mapped[str | None] = mapped_column(String(100))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime)
    available_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)


class Calibration(Base):
    __tablename__ = "calibrations"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("processing_runs.id", ondelete="SET NULL"))
    source: Mapped[str] = mapped_column(String(10), nullable=False)      # manual | model
    landmarks: Mapped[dict] = mapped_column(JSON, nullable=False)        # name -> [x, y] image pixels
    homography: Mapped[list | None] = mapped_column(JSON)                # 3x3, court metres -> image pixels
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_ms: Mapped[int | None] = mapped_column(Integer)
    n_points: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    mean_px: Mapped[float | None] = mapped_column(Float)
    max_px: Mapped[float | None] = mapped_column(Float)
    mean_m: Mapped[float | None] = mapped_column(Float)                  # the same error, on the court plane
    quality: Mapped[str] = mapped_column(String(10), default="none", nullable=False)   # good | fair | poor | none
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = _created()


class Track(Base):
    __tablename__ = "tracks"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("processing_runs.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(50), nullable=False)       # tracker's id for this identity
    match_player_id: Mapped[str | None] = mapped_column(ForeignKey("match_players.id", ondelete="SET NULL"))
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    n_points: Mapped[int] = mapped_column(Integer, nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    coverage: Mapped[float] = mapped_column(Float, nullable=False)       # share of the video this track is present
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    # [[t_ms, x1, y1, x2, y2, confidence], ...] in image pixels, time ascending
    points: Mapped[list] = mapped_column(JSON, nullable=False, deferred=True)
    # who said which player this is: "person" (a coach; never changed automatically) or "auto" (pbapi.identity)
    assigned_by: Mapped[str | None] = mapped_column(String(10))
    assign_confidence: Mapped[float | None] = mapped_column(Float)
    assign_reason: Mapped[str | None] = mapped_column(String(200))
    # colour description of the player's clothing (pbml.components.player_identity)
    appearance: Mapped[dict | None] = mapped_column(JSON, deferred=True)
    created_at: Mapped[datetime] = _created()


class BallTrack(Base):
    __tablename__ = "ball_tracks"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("processing_runs.id", ondelete="CASCADE"), index=True)
    n_points: Mapped[int] = mapped_column(Integer, nullable=False)
    visible_share: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    # [[t_ms, x, y, confidence], ...] in image pixels
    points: Mapped[list] = mapped_column(JSON, nullable=False, deferred=True)
    created_at: Mapped[datetime] = _created()


class Rally(Base):
    __tablename__ = "rallies"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("processing_runs.id", ondelete="SET NULL"))
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    game: Mapped[int | None] = mapped_column(Integer)
    winner: Mapped[str | None] = mapped_column(String(4))                # us | them | None = unknown
    ended_by: Mapped[str] = mapped_column(String(10), default="unknown", nullable=False)
    tags: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    bookmarked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    provenance: Mapped[str] = mapped_column(String(20), nullable=False)
    annotation_status: Mapped[str] = mapped_column(String(20), default="unreviewed", nullable=False)
    original: Mapped[dict | None] = mapped_column(JSON)                  # first inferred values, never edited
    model_version: Mapped[str | None] = mapped_column(String(100))
    deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (Index("ix_events_match_time", "match_id", "timestamp_ms"),)
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False)
    rally_id: Mapped[str | None] = mapped_column(ForeignKey("rallies.id", ondelete="SET NULL"), index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("processing_runs.id", ondelete="SET NULL"))
    timestamp_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[str] = mapped_column(String(20), default="shot", nullable=False)
    actor_track_id: Mapped[str | None] = mapped_column(ForeignKey("tracks.id", ondelete="SET NULL"))
    actor_player_id: Mapped[str | None] = mapped_column(ForeignKey("match_players.id", ondelete="SET NULL"))
    shot_class: Mapped[str | None] = mapped_column(String(20))
    image_xy: Mapped[list | None] = mapped_column(JSON)
    court_xy_m: Mapped[list | None] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    provenance: Mapped[str] = mapped_column(String(20), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(100))
    annotation_status: Mapped[str] = mapped_column(String(20), default="unreviewed", nullable=False)
    original: Mapped[dict | None] = mapped_column(JSON)
    clip_start_ms: Mapped[int | None] = mapped_column(Integer)
    clip_end_ms: Mapped[int | None] = mapped_column(Integer)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = _created()
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)


class Correction(Base):
    __tablename__ = "corrections"
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    object_type: Mapped[str] = mapped_column(String(20), nullable=False)   # shot_event | rally | track
    object_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    field: Mapped[str] = mapped_column(String(40), nullable=False)
    original_value: Mapped[str | None] = mapped_column(Text)             # JSON-encoded
    corrected_value: Mapped[str | None] = mapped_column(Text)            # JSON-encoded
    reason: Mapped[str | None] = mapped_column(Text)
    guideline_version: Mapped[str | None] = mapped_column(String(20))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False)
    review_status: Mapped[str] = mapped_column(String(10), default="pending", nullable=False)   # pending | accepted | rejected
    reviewed_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = _created()


class MetricSnapshot(Base):
    __tablename__ = "metric_snapshots"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    metric_version: Mapped[str] = mapped_column(String(30), nullable=False)
    values: Mapped[dict] = mapped_column(JSON, nullable=False)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = _created()


class Insight(Base):
    __tablename__ = "insights"
    id: Mapped[str] = _pk()
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False, index=True)
    snapshot_id: Mapped[str | None] = mapped_column(ForeignKey("metric_snapshots.id", ondelete="SET NULL"))
    key: Mapped[str] = mapped_column(String(60), nullable=False)         # rule that produced it
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    metric_id: Mapped[str] = mapped_column(String(60), nullable=False)
    metric_definition: Mapped[str] = mapped_column(Text, nullable=False)
    sample: Mapped[dict] = mapped_column(JSON, nullable=False)           # {matches, rallies, events}
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False)         # {rally_ids: [...], event_ids: [...]}
    confidence: Mapped[str] = mapped_column(String(10), nullable=False)  # high | medium | low
    caveats: Mapped[str] = mapped_column(Text, nullable=False)
    coach_note: Mapped[str | None] = mapped_column(Text)
    generation_version: Mapped[str] = mapped_column(String(60), nullable=False)
    status: Mapped[str] = mapped_column(String(10), default="active", nullable=False)   # active | rejected | stale
    created_at: Mapped[datetime] = _created()


class InsightFeedback(Base):
    """Coach opinion about an insight. Kept apart from events and corrections: it is not ground truth."""

    __tablename__ = "insight_feedback"
    __table_args__ = (UniqueConstraint("insight_id", "user_id", name="uq_feedback_per_user"),)
    id: Mapped[str] = _pk()
    insight_id: Mapped[str] = mapped_column(ForeignKey("insights.id", ondelete="CASCADE"), nullable=False, index=True)
    insight_key: Mapped[str] = mapped_column(String(60), nullable=False)
    match_id: Mapped[str] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), nullable=False)
    rating: Mapped[str] = mapped_column(String(12), nullable=False)      # useful | not_useful
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _created()


class AuditLog(Base):
    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_ws_time", "workspace_id", "created_at"),)
    id: Mapped[str] = _pk()
    workspace_id: Mapped[str | None] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    actor_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    match_id: Mapped[str | None] = mapped_column(String(36), index=True)   # no foreign key: the row outlives the match
    action: Mapped[str] = mapped_column(String(60), nullable=False)
    object_type: Mapped[str | None] = mapped_column(String(30))
    object_id: Mapped[str | None] = mapped_column(String(80))
    detail: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = _created()
