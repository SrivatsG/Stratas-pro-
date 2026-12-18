"""Core match records shared by the ML pipeline, the API and the dashboard.

Conventions
- Times are integer milliseconds from the start of the source video.
- Court coordinates are metres in the normalized court frame: x across the court
  (-3.05 .. 3.05, left to right as seen from the near baseline), y along it
  (0 at the near baseline .. 13.41 at the far baseline), net at y = 6.705.
- Anything a model is unsure about stays nullable or "unknown"; never fabricate precision.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1.0"

Confidence = Annotated[float, Field(ge=0.0, le=1.0)]
Millis = Annotated[int, Field(ge=0)]


class ShotClass(str, Enum):
    serve = "serve"
    return_ = "return"
    dink = "dink"
    drive = "drive"
    drop = "drop"
    volley = "volley"
    lob = "lob"
    overhead = "overhead"
    reset = "reset"
    unknown = "unknown"


class Provenance(str, Enum):
    model_candidate = "model_candidate"
    human_label = "human_label"
    coach_verified = "coach_verified"
    coach_corrected = "coach_corrected"


class AnnotationStatus(str, Enum):
    unreviewed = "unreviewed"
    needs_review = "needs_review"
    verified = "verified"
    rejected = "rejected"


class Team(str, Enum):
    us = "us"
    them = "them"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)
    schema_version: str = SCHEMA_VERSION


class Clip(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_ms: Millis
    end_ms: Millis

    @model_validator(mode="after")
    def _ordered(self) -> "Clip":
        if self.end_ms < self.start_ms:
            raise ValueError("clip end_ms is before start_ms")
        return self


class Match(Record):
    match_id: str
    workspace_id: str
    asset_id: str
    date: str  # ISO date
    event: str | None = None
    format: Literal["singles", "doubles", "mixed_doubles"]
    team_us: list[str]
    team_them: list[str]
    camera_profile: Literal["fixed_elevated", "fixed_baseline", "broadcast", "other"]
    rights_status: Literal["authorised", "pending", "restricted"]


class TrackPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_ms: Millis
    bbox_xyxy: tuple[float, float, float, float]
    court_xy_m: tuple[float, float] | None = None
    confidence: Confidence


class Track(Record):
    track_id: str
    match_id: str
    player_id: str | None = None  # identity hypothesis; None until assigned
    team: Team | None = None
    points: list[TrackPoint]
    model_version: str


class Rally(Record):
    rally_id: str
    match_id: str
    start_ms: Millis
    end_ms: Millis
    winner: Team | None = None
    ended_by: Literal["winner", "error", "unknown"] = "unknown"
    confidence: Confidence
    provenance: Provenance
    annotation_status: AnnotationStatus = AnnotationStatus.unreviewed

    @model_validator(mode="after")
    def _ordered(self) -> "Rally":
        if self.end_ms < self.start_ms:
            raise ValueError("rally end_ms is before start_ms")
        return self


class ShotEvent(Record):
    event_id: str
    match_id: str
    rally_id: str | None = None
    timestamp_ms: Millis
    event_type: Literal["shot", "bounce", "rally_start", "rally_end"] = "shot"
    actor_track_id: str | None = None
    shot_class: ShotClass | None = None
    image_xy: tuple[float, float] | None = None
    court_xy_m: tuple[float, float] | None = None
    confidence: Confidence
    provenance: Provenance
    model_version: str | None = None
    annotation_status: AnnotationStatus = AnnotationStatus.unreviewed
    source_clip: Clip | None = None

    @model_validator(mode="after")
    def _shot_has_class(self) -> "ShotEvent":
        if self.event_type == "shot" and self.shot_class is None:
            raise ValueError("shot events need a shot_class (use 'unknown' when undecidable)")
        if self.provenance == Provenance.model_candidate.value and not self.model_version:
            raise ValueError("model candidates must record model_version")
        return self


class Correction(Record):
    """A human change to a model output. The original value is never overwritten."""

    correction_id: str
    object_type: Literal["shot_event", "rally", "track"]
    object_id: str
    field: str
    original_value: str | None
    corrected_value: str | None
    user_id: str
    created_at: str  # ISO timestamp
    review_status: Literal["pending", "accepted", "rejected"] = "pending"


class ProcessingRun(Record):
    run_id: str
    match_id: str
    input_sha256: str
    pipeline_version: str
    model_versions: dict[str, str]
    config_hash: str
    status: Literal["queued", "processing", "completed", "partial", "failed"]
    started_at: str | None = None
    finished_at: str | None = None


ALL_MODELS = [Match, Track, Rally, ShotEvent, Correction, ProcessingRun]
