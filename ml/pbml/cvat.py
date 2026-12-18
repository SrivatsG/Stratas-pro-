"""Import CVAT exports ("CVAT for video 1.1" and "CVAT for images 1.1" XML) into labels.jsonl.

Labelling convention (docs/annotation_guidelines/handbook.md):
  player   box track per player. The track id is the identity; an optional text attribute
           "player" overrides it (useful when a player's track was split).
  ball     points track with one point. Mark it "outside" when the ball is not in the frame
           and "occluded" when it is hidden but in play.
  court    one points shape or track per landmark, labelled with the landmark name
           (near_left_corner, ..., far_centre_baseline). "occluded" = position known but hidden.

Frame numbers in the XML index the extracted frames of the same video: frame N is the N-th file
(sorted by name) in the frames folder, which is how `pbml frames` writes them.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

from . import court
from .datasets import BallClip, CourtSample, DetectionSample, TrackClip

KINDS = ("players", "tracks", "ball", "court")


def _flag(element, name: str) -> bool:
    return element.get(name, "0") == "1"


def _points(element) -> list[tuple[float, float]]:
    return [tuple(float(v) for v in pair.split(",")) for pair in element.get("points", "").split(";") if pair]


class CvatExport:
    """The annotations of one CVAT task, indexed by frame."""

    def __init__(self, path: Path):
        root = ElementTree.parse(path).getroot()
        if root.tag != "annotations":
            raise ValueError(f"{path} is not a CVAT XML export (root element is <{root.tag}>)")
        self.path = Path(path)
        self.frame_names: dict[int, str] = {}
        self.boxes: dict[int, list[dict]] = defaultdict(list)       # frame -> [{"player", "box"}]
        self.ball: dict[int, dict] = {}                              # frame -> {"x", "y", "vis"}
        self.landmarks: dict[int, dict[str, tuple[float, float, int]]] = defaultdict(dict)
        self.size: int | None = None
        size = root.findtext("meta/task/size") or root.findtext("meta/job/size")
        if size and size.isdigit():
            self.size = int(size)

        for track in root.iter("track"):
            label, tid = (track.get("label") or "").strip(), track.get("id", "?")
            for shape in track:
                if shape.tag not in ("box", "points") or shape.get("frame") is None:
                    continue
                self._add(label, int(shape.get("frame")), shape, f"t{tid}")
        for image in root.iter("image"):
            frame = int(image.get("id"))
            self.frame_names[frame] = image.get("name", "")
            for n, shape in enumerate(image):
                if shape.tag in ("box", "points"):
                    self._add((shape.get("label") or "").strip(), frame, shape, f"s{n}")

    def _add(self, label: str, frame: int, shape, default_id: str) -> None:
        outside, occluded = _flag(shape, "outside"), _flag(shape, "occluded")
        if label == "player" and shape.tag == "box":
            if outside:
                return
            name = next((a.text.strip() for a in shape.iter("attribute") if a.get("name") == "player" and a.text and a.text.strip()), default_id)
            box = [float(shape.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
            if box[2] > box[0] and box[3] > box[1]:
                self.boxes[frame].append({"player": name, "box": box})
        elif label == "ball" and shape.tag == "points":
            pts = _points(shape)
            if outside or not pts:
                self.ball[frame] = {"vis": "out"}
            elif occluded:
                self.ball[frame] = {"vis": "occluded"}
            else:
                self.ball[frame] = {"x": pts[0][0], "y": pts[0][1], "vis": "visible"}
        elif label in court.LANDMARK_NAMES and shape.tag == "points":
            pts = _points(shape)
            if pts and not outside:
                self.landmarks[frame][label] = (pts[0][0], pts[0][1], 1 if occluded else 2)

    def labelled_frames(self, kind: str) -> list[int]:
        source = {"players": self.boxes, "tracks": self.boxes, "ball": self.ball, "court": self.landmarks}[kind]
        return sorted(source)


def _frame_files(dataset_dir: Path, frames: str, pattern: str) -> list[Path]:
    from .datasets import IMAGE_SUFFIXES

    folder = Path(dataset_dir) / frames
    files = sorted(p for p in folder.glob(pattern) if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no frames match {folder / pattern}; extract them first (pbml frames) or check --frames")
    return files


def convert(export: CvatExport, kind: str, *, item_id: str, dataset_dir: Path, frames: str, pattern: str = "*", fps: float | None = None,
            every: int = 1, clip_id: str | None = None, rallies: int = 1) -> list[dict]:
    """Rows for labels.jsonl. `frames` is the frames folder relative to the dataset folder."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    files = _frame_files(dataset_dir, frames, pattern)
    labelled = export.labelled_frames(kind)
    if not labelled:
        raise ValueError(f"{export.path}: no '{'player' if kind in ('players', 'tracks') else kind}' annotations found")
    if labelled[-1] >= len(files):
        raise ValueError(f"{export.path} labels frame {labelled[-1]} but {Path(dataset_dir) / frames} has only {len(files)} frames")

    def image_of(frame: int) -> str:
        return files[frame].relative_to(dataset_dir).as_posix()

    rows: list[dict] = []
    if kind == "players":
        for frame in labelled[::max(1, every)]:
            rows.append(DetectionSample(item_id=item_id, image=image_of(frame), boxes=[b["box"] for b in export.boxes[frame]]).model_dump())
    elif kind == "court":
        for frame in labelled[::max(1, every)]:
            found = export.landmarks[frame]
            if len(found) < 4:
                continue
            keypoints = [list(found[name]) if name in found else [0.0, 0.0, 0] for name in court.LANDMARK_NAMES]
            rows.append(CourtSample(item_id=item_id, image=image_of(frame), keypoints=keypoints).model_dump())
        if not rows:
            raise ValueError(f"{export.path}: no frame has at least 4 court landmarks")
    else:
        if fps is None or fps <= 0:
            raise ValueError("--fps is required for tracks and ball clips")
        base = {"item_id": item_id, "clip_id": clip_id or f"{item_id}_{Path(frames).name}", "frames": frames, "pattern": pattern, "fps": fps}
        if kind == "tracks":
            boxes = [{"frame": f, **b} for f in labelled for b in export.boxes[f]]
            rows.append(TrackClip(**base, rallies=rallies, boxes=boxes).model_dump())
        else:
            rows.append(BallClip(**base, ball=[{"frame": f, **export.ball[f]} for f in labelled]).model_dump())
    return rows


def append_labels(dataset_dir: Path, rows: list[dict], replace_item: str | None = None) -> int:
    """Add rows to <dataset>/labels.jsonl. With `replace_item`, that item's existing rows of the same shape are dropped first."""
    path = Path(dataset_dir) / "labels.jsonl"
    existing = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
    if replace_item is not None and rows:
        shape = frozenset(rows[0])
        existing = [r for r in existing if not (r.get("item_id") == replace_item and frozenset(r) == shape)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in existing + rows), encoding="utf-8")
    return len(existing) + len(rows)
