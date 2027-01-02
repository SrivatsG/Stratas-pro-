"""Whole-video inference: chain the trained components over one match recording.

    court calibration -> player detection + tracking -> ball -> per-frame features
    -> rally segmentation -> contact spotting -> shot classification

Every stage is optional. A stage whose model is not configured, or whose inputs are missing, is
reported as "skipped" with the reason, and the stages that can still run do. The minimum is the
pretrained player detector, which needs no training: it gives player tracks on any footage.

Models are listed in a JSON file (component -> checkpoint):

    {"court_calibration": "ml/runs/court/best.pt",
     "player_detection": "pretrained",
     "player_tracking": "ml/runs/tracking/tracker.json",
     "ball_tracking": "ml/runs/ball/best.pt",
     "rally_segmentation": "ml/runs/rally/best.pt",
     "contact_spotting": "ml/runs/contact/best.pt",
     "shot_classification": "ml/runs/shot/lgbm/best.json",
     "options": {"target_fps": 30, "batch_size": 4}}

The result dict is the contract the API worker stores (see apps/api/pbapi/pipeline/perception.py).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

from . import court, features as F_

STAGES = ("calibration", "players", "ball", "rallies", "shots")
COMPONENT_KEYS = ("court_calibration", "player_detection", "player_tracking", "ball_tracking", "rally_segmentation",
                  "contact_spotting", "shot_classification")
OPTION_DEFAULTS = {"target_fps": 30.0, "batch_size": 4, "court_frames": 15, "court_line_frames": 6, "ball_stride": 3, "hitter_min_confidence": 0.5,
                   # describe each track's clothing so a coach can name each player once and the rest follows
                   "describe_players": True,
                   # without trained rally / contact models, propose rallies and shot times from paddle sounds
                   "audio_contacts": True}
LOOKS_PER_S = 6.0            # how often each player's clothing is described while detecting
PRETRAINED = "pretrained"
PRETRAINED_VERSION = "rtdetr_v2_r18vd-coco-pretrained"

Progress = Callable[[str, float], None]


def load_models_file(path: Path | None) -> dict:
    """Read the models file. Missing file = pretrained player detection only. Relative paths are taken from the file's folder."""
    models: dict = {"player_detection": PRETRAINED, "options": dict(OPTION_DEFAULTS)}
    if path is None:
        return models
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - set(COMPONENT_KEYS) - {"options"}
    if unknown:
        raise ValueError(f"{path}: unknown entries {sorted(unknown)}; allowed: {', '.join(COMPONENT_KEYS)}, options")
    bad = set(data.get("options", {})) - set(OPTION_DEFAULTS)
    if bad:
        raise ValueError(f"{path}: unknown options {sorted(bad)}; allowed: {', '.join(OPTION_DEFAULTS)}")
    models["options"].update(data.get("options", {}))
    for key in COMPONENT_KEYS:
        value = data.get(key)
        if value in (None, ""):
            continue
        if key == "player_detection" and value == PRETRAINED:
            models[key] = PRETRAINED
            continue
        checkpoint = Path(value)
        if not checkpoint.is_absolute():
            checkpoint = (path.parent / checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{path}: {key} points to {checkpoint}, which does not exist")
        models[key] = checkpoint
    return models


def version_of(component: str, checkpoint: Path | str) -> str:
    """A stable name for a checkpoint: component plus the first 12 hex digits of the file's SHA-256."""
    if str(checkpoint) == PRETRAINED:
        return PRETRAINED_VERSION
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return f"{component}@{digest.hexdigest()[:12]}"


class VideoFrames:
    """Frames of a video on a regular grid (every `step`-th source frame), read forwards, as RGB arrays.

    `window` = (start_ms, end_ms) reads only that part of the file; frame 0 and time 0 are then its start."""

    def __init__(self, path: Path, target_fps: float | None = None, window: tuple[int, int | None] | None = None):
        import cv2

        self._cv2 = cv2
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise ValueError(f"could not open {self.path} as a video")
        self.src_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.src_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.src_fps <= 0 or self.src_frames < 2 or self.width <= 0 or self.height <= 0:
            raise ValueError(f"{self.path} reports no usable frames (fps {self.src_fps}, frames {self.src_frames})")
        self.first = 0                                  # source frame the grid starts at
        if window is not None:
            self.first = min(self.src_frames, max(0, int(round(window[0] * self.src_fps / 1000.0))))
            last = self.src_frames if window[1] is None else min(self.src_frames, int(round(window[1] * self.src_fps / 1000.0)))
            self.src_frames = last - self.first
            if self.src_frames < 2:
                raise ValueError(f"{self.path}: nothing to read between {window[0]} and {window[1]} ms")
        self.step = max(1, int(round(self.src_fps / target_fps))) if target_fps else 1
        self.fps = self.src_fps / self.step
        self.n = (self.src_frames + self.step - 1) // self.step
        self._next = self.first                         # next source frame the decoder will return
        self._recent: deque[tuple[int, np.ndarray]] = deque(maxlen=8)
        self._last: np.ndarray | None = None
        if self.first:
            self.rewind()

    def __len__(self) -> int:
        return self.n

    def time_ms(self, i: int) -> int:
        return int(round(i * self.step * 1000.0 / self.src_fps))

    def read(self, i: int) -> np.ndarray:
        """Grid frame i. Reading backwards by more than a few frames re-seeks (slow); the pipeline reads forwards."""
        for index, frame in self._recent:
            if index == i:
                return frame
        target = self.first + i * self.step
        if target < self._next:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, target)
            self._next = target
        while self._next < target:
            if not self.cap.grab():
                break
            self._next += 1
        ok, bgr = self.cap.read()
        self._next += 1
        if not ok:
            # Containers sometimes report a few more frames than they hold; repeat the last good frame.
            if self._last is None:
                raise ValueError(f"{self.path}: frame {target} could not be decoded")
            frame = self._last
        else:
            frame = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
            self._last = frame
        self._recent.append((i, frame))
        return frame

    def sample(self, count: int) -> list[tuple[int, np.ndarray]]:
        """`count` frames spread evenly over the video (seeks; leaves the reader at the start)."""
        picks = np.unique(np.linspace(0, self.n - 1, num=min(count, self.n)).round().astype(int))
        out = []
        for i in picks:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, self.first + int(i) * self.step)
            ok, bgr = self.cap.read()
            if ok:
                out.append((int(i), self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)))
        self.rewind()
        return out

    def rewind(self) -> None:
        self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, self.first)
        self._next = self.first
        self._recent.clear()

    def close(self) -> None:
        self.cap.release()


# ---------- stages ----------

def suggest_court(video: VideoFrames, count: int) -> dict | None:
    """The court found from its painted lines (no trained model), for a person to check. None when unsure or the camera moves."""
    from .components import court_lines

    frames = video.sample(count + 2)[1:-1]                        # not the very first and last: often someone at the camera
    found = court_lines.agree_on_court([image for _, image in frames]) if len(frames) >= 2 else None
    if found is None:
        return None
    return {"landmarks": found["landmarks"], "homography": found["homography"].tolist(), "frame_ms": video.time_ms(frames[found["frame"]][0]),
            "score": found["score"], "agree": found["agree"], "frames": found["frames"], "version": court_lines.VERSION}


def calibrate(video: VideoFrames, checkpoint: Path, device, count: int) -> dict | None:
    """Court landmarks from the keypoint model, pooled over frames spread through the video (per-landmark median)."""
    import torch

    from . import imaging
    from .components import court_calibration as cc

    model, meta = cc.load_model(checkpoint, device)
    h, w = int(meta["model"]["input_size"][0]), int(meta["model"]["input_size"][1])
    m = imaging.resize_matrix((video.width, video.height), (w, h))
    frames = video.sample(count)
    if not frames:
        return None
    batch = torch.stack([imaging.to_tensor(imaging.warp_image(img, m, (w, h)), normalise=True) for _, img in frames]).to(device)
    with torch.no_grad():
        kps = cc.decode_keypoints(model(batch))
    kps[:, :, 0] *= video.width / w
    kps[:, :, 1] *= video.height / h
    threshold = float(meta["eval"]["keypoint_threshold"])
    pooled = np.zeros((court.NUM_LANDMARKS, 3))
    for k in range(court.NUM_LANDMARKS):
        seen = kps[kps[:, k, 2] >= threshold, k]
        if len(seen) >= max(1, len(frames) // 3):
            pooled[k] = (*np.median(seen[:, :2], axis=0), float(np.median(seen[:, 2])))
    homography = cc.homography_from_keypoints(pooled, threshold, float(meta["eval"]["ransac_px"]) * video.width / w)
    if homography is None:
        return None
    landmarks = {court.LANDMARK_NAMES[k]: [round(float(pooled[k, 0]), 2), round(float(pooled[k, 1]), 2)]
                 for k in range(court.NUM_LANDMARKS) if pooled[k, 2] >= threshold}
    return {"landmarks": landmarks, "homography": homography, "frame_ms": video.time_ms(frames[len(frames) // 2][0])}


def track_players(video: VideoFrames, detector: Path | str, tracker_file: Path | None, device, batch_size: int,
                  progress: Callable[[float], None], homography: np.ndarray | None = None, stats: dict | None = None,
                  describe: bool = True, max_players: int | None = None) -> list[dict]:
    """Detect players on every grid frame, then track. Returns [{"track_id", "points": [[t_ms, x1, y1, x2, y2, score], ...]}].

    `max_players` caps how many people are followed at once (fewer than four for one-sided footage).
    With a court homography, people standing off court (spectators, players on other courts) are
    ignored; `stats["off_court"]` then counts the detections dropped. With `describe`, clothing is
    described a few times a second: the tracker uses it, and each track carries it as "appearance"."""
    from . import metrics
    from .components import player_detection as pd, player_identity as pi, player_tracking as pt

    if str(detector) == PRETRAINED:
        model, prep = pd.build_model(dict(pd.MODEL_DEFAULTS))
        model = model.to(device).eval()
    else:
        model, meta = pd.load_model(Path(detector), device)
        prep = meta["preprocessing"]
    params = dict(pt.TRACKER_DEFAULTS)
    if tracker_file is not None:
        params.update(pt.load_tracker(tracker_file)["tracker"])
    if max_players:
        params["max_players"] = max_players
    video.rewind()
    detections: pt.Detections = []
    looks: pt.Looks = {}
    look_every = max(1, int(round(video.fps / LOOKS_PER_S)))
    for start in range(0, video.n, batch_size):
        images = [video.read(i) for i in range(start, min(video.n, start + batch_size))]
        found = pd.detect_images(model, prep, images, device, min_score=min(0.05, params["min_score"]), batch_size=batch_size)
        for k, rows in enumerate(found):
            if describe and (start + k) % look_every == 0:
                described = pi.describe_clear(images[k], rows)
                if described:
                    looks[start + k] = described
        detections.extend(found)
        progress(start / video.n)
    if homography is not None:
        detections, dropped = pt.court_filter(detections, homography, params)
        if stats is not None:
            stats["off_court"] = dropped
    tracks = pt.track_clip(detections, video.fps, params, homography, looks)
    out = []
    for tid in sorted(tracks):
        points = []
        for frame, box in tracks[tid]:
            rows = detections[frame] if frame < len(detections) else []
            score = max((s for b, s in rows if metrics.iou(b, box) >= 0.5), default=0.5)
            points.append([video.time_ms(frame), *(float(v) for v in box), float(score)])
        if points:
            seen = [(video.time_ms(tracks[tid][i][0]), v) for i, v in pt.track_looks(tracks[tid], looks)]
            out.append({"track_id": str(tid), "points": points, "appearance": pi.summarise(seen)})
    return out


def track_ball(video: VideoFrames, checkpoint: Path, device, stride: int, progress: Callable[[float], None]) -> list[list[float]]:
    """Ball candidates above the model's tuned threshold: [[t_ms, x, y, score], ...]."""
    from .components import ball_tracking as bt

    model, meta = bt.load_model(checkpoint, device)
    cfg = meta["model"]
    background = None
    if cfg["background"]:
        sampled = [img for _, img in video.sample(25)]
        background = np.median(np.stack(sampled), axis=0).astype(np.uint8)
    video.rewind()
    preds = bt.predict_frames(model, cfg, video.n, video.read, background, device, stride=max(1, stride), progress=progress)
    threshold = float(meta["threshold"])
    return [[video.time_ms(i), float(x), float(y), float(score)] for i, (x, y, score) in enumerate(preds) if score >= threshold]


def track_records(tracks: list[dict], homography: np.ndarray | None) -> list[dict]:
    """Tracker output -> shared-schema style Track records (with court positions when calibrated)."""
    records = []
    for track in tracks:
        arr = np.asarray(track["points"], dtype=np.float64)
        court_xy = None
        if homography is not None and len(arr):
            feet = np.stack([(arr[:, 1] + arr[:, 3]) / 2, arr[:, 4]], axis=1)
            court_xy = court.image_to_court(homography, feet)
        points = [{"t_ms": int(p[0]), "bbox_xyxy": [float(v) for v in p[1:5]], "confidence": float(min(1.0, max(0.0, p[5]))),
                   "court_xy_m": None if court_xy is None else [float(court_xy[i, 0]), float(court_xy[i, 1])]}
                  for i, p in enumerate(arr)]
        records.append({"track_id": str(track["track_id"]), "points": points})
    return records


def _slot_track(records: list[dict], slots: dict[str, int], slot: int, t_ms: float, tolerance_ms: float) -> str | None:
    """The track occupying a player slot at a time (fragments of one player share a slot)."""
    best, best_gap = None, tolerance_ms
    for record in records:
        if slots.get(record["track_id"]) != slot or not record["points"]:
            continue
        times = np.array([p["t_ms"] for p in record["points"]])
        gap = float(np.min(np.abs(times - t_ms)))
        if gap <= best_gap:
            best, best_gap = record["track_id"], gap
    return best


def timeline(mf: F_.MatchFeatures, records: list[dict], models: dict, device, options: dict) -> tuple[list[dict], list[dict], dict]:
    """Rallies and shot events from the per-frame features. Returns (rallies, events, per-stage info)."""
    from .components import contact_spotting as cs, rally_segmentation as rs, shot_classification as sc
    from .components.sequence import predict_sequence

    info: dict = {}
    rallies: list[dict] = []
    if models.get("rally_segmentation"):
        t0 = time.monotonic()
        model, meta = rs.load_model(models["rally_segmentation"], device)
        grid = mf.decimate(meta["model"]["fps"])
        prob = 1.0 / (1.0 + np.exp(-predict_sequence(model, F_.timeline_features(grid), device)["rally"][:, 0]))
        version = version_of("rally_segmentation", models["rally_segmentation"])
        for start, end in rs.decode_rallies(prob, grid.t_ms, meta["threshold"], meta["decode"]):
            inside = prob[(grid.t_ms >= start) & (grid.t_ms < end)]
            rallies.append({"start_ms": int(start), "end_ms": int(end), "model_version": version,
                            "confidence": round(float(inside.mean()) if len(inside) else 0.5, 3)})
        info["rallies"] = {"status": "done", "detail": f"{len(rallies)} rallies", "seconds": time.monotonic() - t0, "model_version": version}

    events: list[dict] = []
    if models.get("contact_spotting"):
        t0 = time.monotonic()
        model, meta = cs.load_model(models["contact_spotting"], device)
        contacts = cs.predict_contacts(model, meta, mf, device)
        if rallies:
            contacts = [c for c in contacts if any(r["start_ms"] <= c["t_ms"] <= r["end_ms"] for r in rallies)]
        contact_version = version_of("contact_spotting", models["contact_spotting"])
        index_in_rally: dict[int, int] = {}
        for c in contacts:
            owner = next((i for i, r in enumerate(rallies) if r["start_ms"] <= c["t_ms"] <= r["end_ms"]), -1)
            index_in_rally[owner] = index_in_rally.get(owner, 0) + 1
            c["shot_index"] = index_in_rally[owner] if owner >= 0 else None
        classes = [{"shot_class": "unknown", "confidence": float(c["score"])} for c in contacts]
        version = contact_version
        if models.get("shot_classification") and contacts:
            classifier = sc.ShotClassifier(models["shot_classification"], device)
            classes = classifier.classify(mf, contacts)
            version = version_of("shot_classification", models["shot_classification"])
        for c, cls in zip(contacts, classes):
            frame = int(round(mf.frame_at(c["t_ms"])))
            sure_hitter = c["slot_confidence"] >= options["hitter_min_confidence"]
            track_id = _slot_track(records, mf.track_slots, c["slot"], c["t_ms"], 1000.0) if sure_hitter else None
            ball = mf.ball_xy[frame] if mf.ball_conf[frame] > 0 else None
            xy = mf.players_xy[frame, c["slot"]]
            events.append({
                "timestamp_ms": int(round(c["t_ms"])), "shot_class": cls["shot_class"], "confidence": round(float(cls["confidence"]), 3),
                "contact_score": round(float(c["score"]), 3), "hitter_confidence": round(float(c["slot_confidence"]), 3),
                "actor_track_id": track_id, "model_version": version,
                "image_xy": None if ball is None else [float(ball[0]), float(ball[1])],          # normalised 0..1 here; scaled by the caller
                "court_xy_m": [round(float(xy[0]), 3), round(float(xy[1]), 3)] if sure_hitter and np.all(np.isfinite(xy)) else None,
            })
        detail = f"{len(events)} contacts" + ("" if models.get("shot_classification") else "; no shot classifier, so every class is unknown")
        info["shots"] = {"status": "done", "detail": detail, "seconds": time.monotonic() - t0, "model_version": version}
    return rallies, events, info


# ---------- the whole thing ----------

def _shift(result: dict, by_ms: int) -> None:
    """Move every time in a result by `by_ms`: from times inside the window to times in the file."""
    for track in result["tracks"]:
        track["points"] = [[p[0] + by_ms, *p[1:]] for p in track["points"]]
    if result["ball"]:
        result["ball"]["points"] = [[p[0] + by_ms, *p[1:]] for p in result["ball"]["points"]]
    for rally in result["rallies"]:
        rally["start_ms"], rally["end_ms"] = rally["start_ms"] + by_ms, rally["end_ms"] + by_ms
    for event in result["events"]:
        event["timestamp_ms"] += by_ms
    for found in (result["calibration"], result["court_suggestion"]):
        if found:
            found["frame_ms"] += by_ms


def run_video(video_path: Path, *, models_file: Path | None = None, models: dict | None = None, homography: list | None = None,
              out_dir: Path, device: str = "auto", progress: Progress | None = None, max_players: int | None = None,
              window: tuple[int, int | None] | None = None, wait_for_court: bool = False, singles: bool = False) -> dict:
    """Run every configured stage on one video, or on the part of it inside `window` (start_ms, end_ms).

    With `wait_for_court`, players are not followed unless the court is known (given, or found by the court model):
    without it the people seen longest are followed, and in a crowd those are spectators. The stage says "waiting".

    `singles`: rallies are then read from the sound alone, because singles players often stay at the baseline.

    Times in the result are times in the file. The artifact files count from the start of the window,
    which inference.json records. See the module docstring for the result."""
    from .engine import resolve_device

    models = models or load_models_file(models_file)
    options = {**OPTION_DEFAULTS, **models.get("options", {})}
    dev = resolve_device(device)
    report: Progress = progress or (lambda stage, fraction: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video = VideoFrames(Path(video_path), options["target_fps"], window)
    offset_ms = int(round(video.first * 1000.0 / video.src_fps))
    stages = {s: {"status": "skipped", "detail": "", "seconds": 0.0, "model_version": None} for s in STAGES}
    files: dict[str, str] = {}
    model_seconds = 0.0
    result: dict = {"video": {"fps": round(video.fps, 3), "frame_count": video.n, "width": video.width, "height": video.height,
                              "source_fps": round(video.src_fps, 3), "frame_step": video.step},
                    "stages": stages, "calibration": None, "court_suggestion": None, "tracks": [], "ball": None, "rallies": [], "events": [], "files": files,
                    "device": dev.type, "gpu_seconds": 0.0}

    def timed(name: str, fn):
        nonlocal model_seconds
        t0 = time.monotonic()
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 - one failed stage must not lose the stages that worked
            stages[name] = {"status": "failed", "detail": f"{type(exc).__name__}: {exc}", "seconds": time.monotonic() - t0,
                            "model_version": stages[name].get("model_version")}
            return None
        stages[name]["seconds"] = time.monotonic() - t0
        model_seconds += stages[name]["seconds"]
        return value

    try:
        # 1. court
        h = np.asarray(homography, dtype=np.float64) if homography is not None else None
        report("calibration", 0.0)
        if h is not None:
            stages["calibration"]["detail"] = "using the calibration saved for this match"
        elif models.get("court_calibration"):
            stages["calibration"]["model_version"] = version_of("court_calibration", models["court_calibration"])
            found = timed("calibration", lambda: calibrate(video, models["court_calibration"], dev, int(options["court_frames"])))
            if found is not None:
                h = found["homography"]
                result["calibration"] = {"landmarks": found["landmarks"], "frame_ms": found["frame_ms"]}
                stages["calibration"].update(status="done", detail=f"{len(found['landmarks'])} landmarks found")
            elif stages["calibration"]["status"] != "failed":
                stages["calibration"].update(status="failed", detail="the court model could not find enough landmarks; calibrate by hand")
        else:
            stages["calibration"]["detail"] = "no court model configured; calibrate by hand in the review workspace"
            if options["court_line_frames"]:
                found = timed("calibration", lambda: suggest_court(video, int(options["court_line_frames"])))
                model_seconds -= stages["calibration"]["seconds"]                # no model and no GPU in this
                if found is not None:
                    result["court_suggestion"] = found
                    stages["calibration"].update(status="skipped", detail="a court was found from its lines; check it and save it in the review workspace")
                elif stages["calibration"]["status"] != "failed":
                    stages["calibration"].update(status="skipped", detail="no court could be found from its lines; calibrate by hand in the review workspace")

        # 2. players
        report("players", 0.0)
        tracks: list[dict] = []
        if models.get("player_detection") and h is None and wait_for_court:
            stages["players"].update(status="waiting", detail="waiting for the court to be marked, to tell players from people beside it")
        elif models.get("player_detection"):
            version = version_of("player_detection", models["player_detection"])
            if models.get("player_tracking"):
                version += " + " + version_of("player_tracking", models["player_tracking"])
            stages["players"]["model_version"] = version
            player_stats: dict = {}
            found_tracks = timed("players", lambda: track_players(video, models["player_detection"], models.get("player_tracking"), dev,
                                                                  int(options["batch_size"]), lambda f: report("players", f),
                                                                  homography=h, stats=player_stats, describe=bool(options.get("describe_players")),
                                                                  max_players=max_players))
            if found_tracks is not None:
                tracks = found_tracks
                detail = f"{len(tracks)} tracks at {video.fps:g} fps"
                if h is not None:
                    detail += f"; {player_stats.get('off_court', 0)} off-court detections ignored"
                    stages["players"]["warnings"] = []
                else:
                    stages["players"]["warnings"] = ["No court calibration: spectators or people beside the court may be "
                                                     "tracked instead of players. Calibrate the court and process again."]
                stages["players"].update(status="done", detail=detail)
                if tracks and options.get("describe_players"):
                    from .components import player_identity

                    t_desc = time.monotonic()
                    bare = [t for t in tracks if not t.get("appearance")]     # never seen clear of others while detecting
                    try:
                        looks = player_identity.describe_tracks(video.path, bare, offset_ms=offset_ms) if bare else {}
                    except Exception as exc:  # noqa: BLE001 - naming falls back to the rules alone
                        stages["players"].setdefault("warnings", []).append(f"Clothing could not be described ({exc}); "
                                                                             "naming players will rely on positions only.")
                    else:
                        for track in bare:
                            track["appearance"] = looks.get(track["track_id"])
                        described = sum(1 for t in tracks if t.get("appearance"))
                        stages["players"]["detail"] += f"; clothing described for {described} tracks"
                    stages["players"]["seconds"] += time.monotonic() - t_desc
        else:
            stages["players"]["detail"] = "no player detector configured"
        records = track_records(tracks, h)
        for record, track in zip(records, tracks):
            record["model_version"] = track["model_version"] = stages["players"]["model_version"]
        result["tracks"] = tracks

        # 3. ball
        report("ball", 0.0)
        ball_points: list[list[float]] = []
        if models.get("ball_tracking"):
            version = version_of("ball_tracking", models["ball_tracking"])
            stages["ball"]["model_version"] = version
            found_ball = timed("ball", lambda: track_ball(video, models["ball_tracking"], dev, int(options["ball_stride"]),
                                                          lambda f: report("ball", f)))
            if found_ball is not None:
                ball_points = found_ball
                result["ball"] = {"model_version": version, "points": ball_points}
                stages["ball"].update(status="done", detail=f"ball found in {len(ball_points)} of {video.n} frames")
        else:
            stages["ball"]["detail"] = "no ball model configured"

        # 4. timeline models need calibrated tracks (the features are court positions)
        report("rallies", 0.0)
        wants_timeline = bool(models.get("rally_segmentation") or models.get("contact_spotting"))
        reason = ("no rally or contact model configured" if not wants_timeline else
                  "needs a court calibration" if h is None else "needs player tracks" if not records else "")
        mf = None
        if h is not None and records:
            ball = [{"t_ms": p[0], "x": p[1], "y": p[2], "confidence": p[3]} for p in ball_points]
            try:
                mf = F_.build_features(records, ball, fps=video.fps, n_frames=video.n, frame_wh=(video.width, video.height))
            except ValueError as exc:
                reason = f"features could not be built: {exc}"
            else:
                mf.save(out_dir / "features.npz")
                files["features.npz"] = str(out_dir / "features.npz")
                if not mf.track_slots:
                    reason = "no track could be placed on a side of the court"
        if wants_timeline and mf is not None and mf.track_slots:
            t0 = time.monotonic()
            try:
                rallies, events, info = timeline(mf, records, models, dev, options)
            except Exception as exc:  # noqa: BLE001
                for name in ("rallies", "shots"):
                    stages[name].update(status="failed", detail=f"{type(exc).__name__}: {exc}")
            else:
                model_seconds += time.monotonic() - t0
                for e in events:
                    if e["image_xy"] is not None:
                        e["image_xy"] = [round(e["image_xy"][0] * video.width, 1), round(e["image_xy"][1] * video.height, 1)]
                result["rallies"], result["events"] = rallies, events
                stages.update({k: {**stages[k], **v} for k, v in info.items()})
                if "rallies" not in info:
                    stages["rallies"]["detail"] = "no rally model configured"
                if "shots" not in info:
                    stages["shots"]["detail"] = "no contact model configured"
                if not ball_points:   # these models read the ball's flight; without it they find little or nothing
                    for name in info:
                        stages[name]["detail"] += " (no ball track was available, so expect few or no results)"
        elif not wants_timeline and options.get("audio_contacts"):
            # 4b. no trained timeline models: propose rallies and shot times from paddle sounds
            from .components import audio_contacts

            report("rallies", 0.0)
            t0 = time.monotonic()
            try:
                # calibrated tracks let it push rally ends on while play still looks live
                rallies, events, info = audio_contacts.detect(video.path, tracks=records if h is not None else None, window=window,
                                                                singles=singles)
            except Exception as exc:  # noqa: BLE001 - no audio is common (muted exports); not a failure of the run
                stages["rallies"]["detail"] = stages["shots"]["detail"] = f"{reason}; paddle sounds not usable ({exc})"
            else:
                result["rallies"], result["events"] = rallies, events
                spent = time.monotonic() - t0
                rally_note = (f"; {info['ends_extended']} ends pushed on while play still looked live"
                              if info["live_play"] else "; rally ends not checked against player movement (needs a calibration)")
                rally_note += f"; {info['resets']} breaks between points seen in the movement" if info["resets"] else ""
                rally_note += f"; {info['tagged_two_points']} tagged to check for two points" if info["tagged_two_points"] else ""
                for name, what, note in (("rallies", f"{info['rallies']} rally candidates", rally_note),
                                         ("shots", f"{info['hits']} shot-time candidates", "")):
                    stages[name].update(status="done", proposed=True, model_version=audio_contacts.VERSION, seconds=spent,
                                        detail=f"{what} from paddle sounds (untrained; check each one). "
                                               f"{info['serve_bounces'] + info['bounce_before_hit'] + info['bounces_by_sound']} ball bounces left out{note}")
        else:
            stages["rallies"]["detail"] = stages["shots"]["detail"] = reason

        # 5. artifacts at full rate
        if records:
            with (out_dir / "tracks.jsonl").open("w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
            files["tracks.jsonl"] = str(out_dir / "tracks.jsonl")
        if ball_points:
            with (out_dir / "ball.jsonl").open("w", encoding="utf-8") as f:
                for p in ball_points:
                    f.write(json.dumps({"t_ms": p[0], "x": round(p[1], 2), "y": round(p[2], 2), "confidence": round(p[3], 4)}) + "\n")
            files["ball.jsonl"] = str(out_dir / "ball.jsonl")
        for name in ("rallies", "events"):
            if result[name]:
                with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                    for row in result[name]:
                        f.write(json.dumps(row) + "\n")
                files[f"{name}.jsonl"] = str(out_dir / f"{name}.jsonl")
    finally:
        video.close()
    for stage in stages.values():
        stage["seconds"] = round(float(stage["seconds"]), 2)
    result["gpu_seconds"] = round(model_seconds, 2) if dev.type == "cuda" else 0.0
    if offset_ms:
        _shift(result, offset_ms)
    (out_dir / "inference.json").write_text(json.dumps({"video": result["video"], "stages": stages, "device": dev.type,
                                                        "window_start_ms": offset_ms,
                                                        "models": {k: str(v) for k, v in models.items() if k != "options"},
                                                        "options": options}, indent=2), encoding="utf-8")
    files["inference.json"] = str(out_dir / "inference.json")
    return result
