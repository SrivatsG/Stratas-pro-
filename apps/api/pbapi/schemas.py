"""Request bodies. Unknown fields are rejected so a typo never silently does nothing."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import CAMERA_PROFILES, FORMATS, ROLES, SHOT_CLASSES, VIEWS

Millis = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1, max_length=200)]
ShotClass = Literal[SHOT_CLASSES]  # type: ignore[valid-type]
Team = Literal["us", "them"]
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Register(Body):
    email: str = Field(max_length=320)
    name: Name
    password: str = Field(min_length=10, max_length=200)
    workspace_name: str | None = Field(default=None, max_length=200)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        if not _EMAIL.match(v):
            raise ValueError("enter a valid email address")
        return v.lower()


class Login(Body):
    email: str = Field(max_length=320)
    password: str = Field(max_length=200)

    @field_validator("email")
    @classmethod
    def _lower(cls, v: str) -> str:
        return v.lower()


class WorkspaceCreate(Body):
    name: Name


class WorkspaceUpdate(Body):
    name: Name | None = None
    retention_days: int | None = Field(default=None, ge=1, le=3650)
    clear_retention: bool = False
    training_opt_in: bool | None = None


class MemberAdd(Body):
    email: str
    role: Literal[ROLES]  # type: ignore[valid-type]

    @field_validator("email")
    @classmethod
    def _lower(cls, v: str) -> str:
        return v.lower()


class PlayerCreate(Body):
    name: Name
    handedness: Literal["R", "L"] | None = None
    is_own: bool = True
    tier: int | None = Field(default=None, ge=0, le=4)
    notes: str | None = Field(default=None, max_length=2000)


class PlayerUpdate(Body):
    name: Name | None = None
    handedness: Literal["R", "L"] | None = None
    is_own: bool | None = None
    tier: int | None = Field(default=None, ge=0, le=4)
    notes: str | None = Field(default=None, max_length=2000)


class TeamPlayer(Body):
    name: Name
    player_id: str | None = None      # roster id; when missing the player is matched by name or created
    in_view: bool = True              # one-sided footage: whether the camera sees this player


class GameScore(Body):
    us: int = Field(ge=0, le=99)
    them: int = Field(ge=0, le=99)


class MatchCreate(Body):
    event: str | None = Field(default=None, max_length=200)
    date: str | None = None
    format: Literal[FORMATS] = "doubles"  # type: ignore[valid-type]
    camera_profile: Literal[CAMERA_PROFILES] = "fixed_elevated"  # type: ignore[valid-type]
    view: Literal[VIEWS] = "full"  # type: ignore[valid-type]
    court: str | None = Field(default=None, max_length=100)
    team_us: list[TeamPlayer] = Field(min_length=1, max_length=2)
    team_them: list[TeamPlayer] = Field(min_length=1, max_length=2)
    score: list[GameScore] | None = Field(default=None, max_length=5)
    rights_confirmed: bool = False

    @field_validator("date")
    @classmethod
    def _date(cls, v: str | None) -> str | None:
        if v is not None and not _DATE.match(v):
            raise ValueError("date must be YYYY-MM-DD")
        return v

    @model_validator(mode="after")
    def _teams(self) -> "MatchCreate":
        need = 1 if self.format == "singles" else 2
        if len(self.team_us) != need or len(self.team_them) != need:
            raise ValueError(f"{self.format.replace('_', ' ')} needs {need} player{'s' if need > 1 else ''} per team")
        if self.view == "one_side" and not any(p.in_view for p in self.team_us + self.team_them):
            raise ValueError("choose at least one player the camera can see")
        return self


class MatchUpdate(Body):
    event: str | None = Field(default=None, max_length=200)
    date: str | None = None
    camera_profile: Literal[CAMERA_PROFILES] | None = None  # type: ignore[valid-type]
    view: Literal[VIEWS] | None = None  # type: ignore[valid-type]
    players_in_view: list[str] | None = Field(default=None, min_length=1, max_length=4)   # match player ids
    camera_still: bool | None = None  # "the camera did not move", when the check got it wrong
    court: str | None = Field(default=None, max_length=100)
    team_us: list[TeamPlayer] | None = Field(default=None, min_length=1, max_length=2)
    team_them: list[TeamPlayer] | None = Field(default=None, min_length=1, max_length=2)
    score: list[GameScore] | None = Field(default=None, max_length=5)
    suppressed_metrics: list[str] | None = None

    @field_validator("date")
    @classmethod
    def _date(cls, v: str | None) -> str | None:
        if v is not None and not _DATE.match(v):
            raise ValueError("date must be YYYY-MM-DD")
        return v


class GroupCreate(Body):
    name: Name
    match_ids: list[str] = Field(min_length=1, max_length=200)


class GroupUpdate(Body):
    name: Name | None = None
    match_ids: list[str] | None = Field(default=None, min_length=1, max_length=200)     # the parts, in order


class GroupNamePlayer(Body):
    current: Name                     # what the player is called now, in every part of the match
    name: Name                        # their real name; matched to the roster, or added to it


class UploadRequest(Body):
    filename: str = Field(min_length=1, max_length=300)
    content_type: str | None = Field(default=None, max_length=100)
    size_bytes: int = Field(gt=0)


class RunStart(Body):
    without_court: bool = False      # follow players although the court is not marked


class CalibrationPut(Body):
    landmarks: dict[str, tuple[float, float]]
    image_width: int = Field(gt=0, le=16384)
    image_height: int = Field(gt=0, le=16384)
    frame_ms: Millis | None = None


class TrackUpdate(Body):
    match_player_id: str | None = None
    reason: str | None = Field(default=None, max_length=500)


class RallyCreate(Body):
    start_ms: Millis
    end_ms: Millis
    game: int | None = Field(default=None, ge=1, le=5)
    winner: Team | None = None
    ended_by: Literal["winner", "error", "unknown"] = "unknown"
    tags: list[str] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _ordered(self) -> "RallyCreate":
        if self.end_ms <= self.start_ms:
            raise ValueError("a rally must end after it starts")
        return self


class RallyUpdate(Body):
    start_ms: Millis | None = None
    end_ms: Millis | None = None
    game: int | None = Field(default=None, ge=1, le=5)
    winner: Team | Literal["unknown"] | None = None      # "unknown" clears the winner
    ended_by: Literal["winner", "error", "unknown"] | None = None
    tags: list[str] | None = Field(default=None, max_length=12)
    bookmarked: bool | None = None
    verified: bool | None = None
    reason: str | None = Field(default=None, max_length=500)


class EventCreate(Body):
    timestamp_ms: Millis
    shot_class: ShotClass = "unknown"
    actor_player_id: str | None = None
    rally_id: str | None = None


class EventUpdate(Body):
    timestamp_ms: Millis | None = None
    shot_class: ShotClass | None = None
    actor_player_id: str | None = None
    clear_actor: bool = False
    verified: bool | None = None
    cannot_determine: bool = False       # "cannot determine from this angle": class becomes unknown, marked verified
    reason: str | None = Field(default=None, max_length=500)


class CorrectionReview(Body):
    review_status: Literal["accepted", "rejected", "pending"]


class InsightUpdate(Body):
    coach_note: str | None = Field(default=None, max_length=2000)
    status: Literal["active", "rejected"] | None = None


class Feedback(Body):
    rating: Literal["useful", "not_useful"]
    comment: str | None = Field(default=None, max_length=2000)


class DeleteConfirm(Body):
    confirm: Literal["delete"]
    reason: str | None = Field(default=None, max_length=500)
