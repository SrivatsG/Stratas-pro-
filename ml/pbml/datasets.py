"""Label contracts for each component and split-aware loading.

A dataset version is a folder (kept out of git, under ml/data/):

    ml/data/ds-<component>-vN/
        labels.jsonl      one JSON object per line, in the shape defined below
        ...               images / frame folders / feature files the labels point to

and a split file made by `pbml split` (ml/datasets/splits/ds-<component>-vN.json) that maps
every item_id to train / val / test / gold / excluded. Paths inside labels.jsonl are relative
to the dataset folder.

Image coordinates are continuous pixels in the source frame: (0, 0) is the top-left corner,
the centre of the top-left pixel is (0.5, 0.5).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .court import NUM_LANDMARKS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
TRAINING_SPLITS = ("train", "val")
Purpose = Literal["train", "report", "gate"]


class _Sample(BaseModel):
    model_config = ConfigDict(extra="ignore")
    item_id: str  # manifest item the sample comes from; decides the split


class CourtSample(_Sample):
    """One frame with the 12 court landmarks, in pbml.court.LANDMARKS order.

    Each keypoint is [x, y, v]: v = 2 visible, 1 occluded but its position is known,
    0 outside the frame (x and y ignored).
    """
    image: str
    keypoints: list[tuple[float, float, int]]

    @model_validator(mode="after")
    def _check(self) -> "CourtSample":
        if len(self.keypoints) != NUM_LANDMARKS:
            raise ValueError(f"expected {NUM_LANDMARKS} keypoints, got {len(self.keypoints)}")
        if any(v not in (0, 1, 2) for _, _, v in self.keypoints):
            raise ValueError("keypoint visibility must be 0, 1 or 2")
        return self


Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def _check_box(b: Box) -> None:
    if not (b[2] > b[0] and b[3] > b[1]):
        raise ValueError(f"box must be x1 < x2 and y1 < y2, got {b}")


class DetectionSample(_Sample):
    """One frame with a box for every player on the court (spectators and officials unlabelled)."""
    image: str
    boxes: list[Box] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "DetectionSample":
        for b in self.boxes:
            _check_box(b)
        return self


class TrackBox(BaseModel):
    model_config = ConfigDict(extra="ignore")
    frame: int = Field(ge=0)  # index into the sorted frame list of the clip
    player: str               # persistent identity within the clip
    box: Box

    @model_validator(mode="after")
    def _check(self) -> "TrackBox":
        _check_box(self.box)
        return self


class _Clip(_Sample):
    clip_id: str
    frames: str               # folder of frames; sorted file names give the frame order
    pattern: str = "*"        # glob inside the folder, e.g. "win0003_*"
    fps: float = Field(gt=0)


class TrackClip(_Clip):
    """A continuous clip (normally one rally) with every player box in every frame."""
    rallies: int = Field(default=1, ge=1)  # rallies covered, for "ID switches per 10 rallies"
    boxes: list[TrackBox]


class BallPoint(BaseModel):
    model_config = ConfigDict(extra="ignore")
    frame: int = Field(ge=0)
    x: float | None = None
    y: float | None = None
    vis: Literal["visible", "occluded", "out"]

    @model_validator(mode="after")
    def _check(self) -> "BallPoint":
        if self.vis == "visible" and (self.x is None or self.y is None):
            raise ValueError("a visible ball needs x and y")
        return self


class BallClip(_Clip):
    """A clip with the ball centre per labelled frame. Frames without an entry are unlabelled."""
    ball: list[BallPoint]

    @model_validator(mode="after")
    def _check(self) -> "BallClip":
        frames = [p.frame for p in self.ball]
        if len(frames) != len(set(frames)):
            raise ValueError(f"clip {self.clip_id}: a frame is labelled twice")
        return self


class Span(BaseModel):
    model_config = ConfigDict(extra="ignore")
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> "Span":
        if self.end_ms <= self.start_ms:
            raise ValueError("span end_ms must be after start_ms")
        return self


class EventLabel(BaseModel):
    """A contact. Field names match shared/schemas ShotEvent, so those records can be used as is."""
    model_config = ConfigDict(extra="ignore")
    timestamp_ms: int = Field(ge=0)
    actor_track_id: str | None = None  # hitter; None = cannot determine
    shot_class: str | None = None
    rally_id: str | None = None
    shot_index: int | None = Field(default=None, ge=1)  # 1 = serve, 2 = return, ...


class SequenceItem(_Sample):
    """One video's per-frame features (see pbml.features) with its timeline labels.

    rallies          every rally in the labelled part of the video
    events           every contact in the labelled part of the video
    labelled_spans   the parts of the video that were labelled; None = the whole video.
                     Anything outside is ignored in training and scoring.
    """
    features: str
    rallies: list[Span] | None = None
    events: list[EventLabel] | None = None
    labelled_spans: list[Span] | None = None


S = TypeVar("S", bound=_Sample)


def read_labels(dataset_dir: Path, model: type[S]) -> list[S]:
    path = Path(dataset_dir) / "labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: a dataset folder needs a labels.jsonl")
    out: list[S] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(model.model_validate_json(line))
        except Exception as e:
            raise ValueError(f"{path} line {n}: {e}") from e
    if not out:
        raise ValueError(f"{path} has no samples")
    return out


def read_split_file(path: Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assignment = data.get("assignment")
    if not isinstance(assignment, dict) or not assignment:
        raise ValueError(f"{path} is not a split file written by `pbml split`")
    return assignment


def select_split(samples: list[S], assignment: dict[str, str], split: str, purpose: Purpose) -> list[S]:
    """Samples of one split, with the data rules enforced.

    - gold is read only by the release gate (purpose="gate");
    - training code (purpose="train") may read train and val, nothing else;
    - every sample must belong to an item in the split file, so unsplit data cannot leak in.
    """
    if split not in ("train", "val", "test", "gold"):
        raise ValueError(f"unknown split {split!r}")
    if split == "gold" and purpose != "gate":
        raise PermissionError("the gold set is for release gates only (evaluate with --split gold)")
    if purpose == "train" and split not in TRAINING_SPLITS:
        raise PermissionError(f"training may only read {TRAINING_SPLITS}, not {split!r}")
    missing = sorted({s.item_id for s in samples} - set(assignment))
    if missing:
        raise ValueError(f"{len(missing)} item(s) are not in the split file (first: {missing[:5]}); "
                         "re-run `pbml split` so every item has a split")
    return [s for s in samples if assignment[s.item_id] == split]


def load_split(dataset_dir: Path, split_file: Path, model: type[S], split: str, purpose: Purpose) -> list[S]:
    return select_split(read_labels(dataset_dir, model), read_split_file(split_file), split, purpose)


def list_frames(dataset_dir: Path, clip: _Clip) -> list[Path]:
    folder = Path(dataset_dir) / clip.frames
    frames = sorted(p for p in folder.glob(clip.pattern) if p.suffix.lower() in IMAGE_SUFFIXES)
    if not frames:
        raise FileNotFoundError(f"clip {clip.clip_id}: no frames match {folder / clip.pattern}")
    return frames
