"""Reading a video's properties and judging whether the footage suits the supported camera profile.

Uses OpenCV only, so it runs on the API host with no GPU and no ffmpeg install.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

SUPPORTED_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
MIN_HEIGHT = 720          # below this the ball is rarely visible; players can still be tracked
MIN_FPS = 24.0
MIN_DURATION_S = 5.0
BLACK_LEVEL = 12.0        # mean grey level (0-255) under which a frame counts as black
CUT_CORRELATION = 0.55    # histogram correlation between samples one second apart; below = a cut or a big camera move
SHARPNESS_FLOOR = 30.0    # Laplacian variance on a 320-px-wide frame; below = blurry
MAX_SAMPLES = 400
CAMERA_MOVES = ("The camera moves during this video. Heat maps and other court positions need a camera that stays still, so they are "
                "turned off for this match. Rallies, shot times and player names still work.")
MAX_PIXELS = 4096 * 2304  # a little above 4K UHD; larger frames are refused before any full decode

# First bytes of the containers we accept. Checked before a file is queued, so a file that is not
# video never reaches the decoders.
_ISO_BMFF_BOXES = {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}   # MP4, MOV, M4V


def container_of(head: bytes) -> str | None:
    """'mp4' / 'matroska' / 'avi' from a file's first 12 bytes, or None when it is none of them."""
    if len(head) >= 8 and head[4:8] in _ISO_BMFF_BOXES:
        return "mp4"
    if head[:4] == bytes.fromhex("1a45dfa3"):
        return "matroska"     # MKV and WebM
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    return None


class VideoError(ValueError):
    """The file cannot be used as match footage."""


def _fourcc(code: float) -> str:
    n = int(code)
    text = "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))
    return text.strip("\x00 ").lower() if text.strip("\x00 ").isprintable() else ""


def probe(path: Path, max_duration_s: int | None = None) -> dict:
    """Width, height, frame rate, frame count, duration and codec. Raises VideoError when unusable."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("The file could not be opened as a video. Upload an MP4 or MOV recording.")
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = _fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        ok, _ = cap.read()
        if not ok or width <= 0 or height <= 0:
            raise VideoError("The video has no readable frames.")
        if not 1.0 <= fps <= 240.0:
            raise VideoError(f"The video reports an unusable frame rate ({fps:.2f} fps).")
        if width * height > MAX_PIXELS:
            raise VideoError(f"The video is {width}x{height}. The largest supported size is 4K (3840x2160).")
        if frames <= 0:
            # Some containers do not store a count; fall back to counting, but stop past the length limit.
            frames, cap_frames = 1, int(fps * (max_duration_s or 6 * 3600)) + 1
            while frames <= cap_frames and cap.grab():
                frames += 1
    finally:
        cap.release()
    duration_s = frames / fps
    if duration_s < MIN_DURATION_S:
        raise VideoError(f"The video is {duration_s:.1f} s long; at least {MIN_DURATION_S:.0f} s is needed.")
    if max_duration_s and duration_s > max_duration_s:
        raise VideoError(f"The video is {duration_s / 60:.0f} min long; the limit is {max_duration_s / 60:.0f} min.")
    warnings = []
    if height < MIN_HEIGHT:
        warnings.append(f"Resolution is {width}x{height}. Below 720p the ball is rarely visible; player tracking can still work.")
    if fps < MIN_FPS:
        warnings.append(f"Frame rate is {fps:.1f} fps. Below {MIN_FPS:.0f} fps fast shots are hard to time.")
    return {"width": width, "height": height, "fps": round(fps, 3), "frame_count": frames, "duration_ms": int(round(duration_s * 1000)),
            "codec": codec or None, "warnings": warnings}


class CameraWatch:
    """Notices a camera that does not stay still, from the background of about one frame a second.

    Every sampled frame is matched to the one in the middle of the video. People move too, but they cover
    little of the picture: the fit follows whatever most of the picture does. The middle frame is the
    reference, so someone steadying the phone in the first seconds does not count against the rest."""

    WIDTH = 640
    MIN_FEATURES = 80         # fewer than this on a frame says nothing (dark, blank or drawn footage)
    MIN_INLIERS = 20
    SHIFT = 0.02              # of the picture's width: about 20 cm on court for a phone behind the baseline
    MOVED_SHARE = 0.10        # this share of frames away from the reference = the camera moved

    def __init__(self) -> None:
        self.orb = cv2.ORB_create(1200, fastThreshold=8)
        self.seen: list[tuple[np.ndarray, np.ndarray]] = []
        self.size = (0, 0)

    def add(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        self.size = (self.WIDTH, max(1, round(self.WIDTH * h / w)))
        grey = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        points, looks = self.orb.detectAndCompute(grey, None)
        if looks is not None and len(points) >= self.MIN_FEATURES:
            self.seen.append((np.float32([p.pt for p in points]), looks))

    def _shift(self, reference: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray]) -> float | None:
        """How far the picture moved, as a share of its width, or None when the two frames do not match at all."""
        pairs = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference[1], other[1], k=2)
                 if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(pairs) < self.MIN_INLIERS:
            return None
        a, b = reference[0][[m.queryIdx for m in pairs]], other[0][[m.trainIdx for m in pairs]]
        fit, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if fit is None or int(inliers.sum()) < self.MIN_INLIERS:
            return None
        w, h = self.size
        grid = np.array([[x * w, y * h] for x in (0.2, 0.5, 0.8) for y in (0.2, 0.5, 0.8)])
        return float(np.linalg.norm(grid @ fit[:, :2].T + fit[:, 2] - grid, axis=1).mean() / w)

    def verdict(self) -> dict:
        """{"moved": True | False | None (could not tell), "share": frames away from the reference, "samples": n}"""
        n = len(self.seen)
        if n < 5:
            return {"moved": None, "share": None, "samples": n}
        reference = self.seen[n // 2]
        shifts = [self._shift(reference, s) for i, s in enumerate(self.seen) if i != n // 2]
        away = sum(1 for s in shifts if s is None or s > self.SHIFT)
        share = away / len(shifts)
        return {"moved": share >= self.MOVED_SHARE, "share": round(share, 3), "samples": n}


def assess_quality(path: Path, progress: Callable[[float], None] | None = None, window: tuple[int, int | None] | None = None) -> dict:
    """Sample about one frame a second and flag black footage, camera cuts, a moving camera and blur.

    `window` (start_ms, end_ms) looks at that part of the video only."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frames <= 0:
            return {"samples": 0, "warnings": ["Footage quality could not be sampled."], "flags": {}}
        first, last = 0, frames
        if window is not None:
            first = min(frames, int(round(window[0] * fps / 1000)))
            last = frames if window[1] is None else min(frames, int(round(window[1] * fps / 1000)))
        step = max(int(round(fps)), (last - first) // MAX_SAMPLES, 1)
        indices = list(range(first, last, step))[:MAX_SAMPLES]
        brightness, sharpness, cuts, black = [], [], [], 0
        watch = CameraWatch()
        previous = None
        position = -1
        for n, index in enumerate(indices):
            if index != position + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            position = index
            if not ok:
                continue
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (320, max(1, round(320 * h / w))), interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            level = float(grey.mean())
            brightness.append(level)
            if level < BLACK_LEVEL:
                black += 1
            else:
                sharpness.append(float(cv2.Laplacian(grey, cv2.CV_64F).var()))
                watch.add(frame)
            hist = cv2.calcHist([grey], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            if previous is not None and level >= BLACK_LEVEL:
                if float(cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL)) < CUT_CORRELATION:
                    cuts.append(int(round(index / fps * 1000)))
            previous = hist
            if progress and n % 20 == 0:
                progress(n / len(indices))
    finally:
        cap.release()
    samples = len(brightness)
    if samples == 0:
        return {"samples": 0, "warnings": ["Footage quality could not be sampled."], "flags": {}}
    black_share = black / samples
    median_sharpness = float(np.median(sharpness)) if sharpness else 0.0
    camera = watch.verdict()
    flags = {"camera_moves": bool(camera["moved"]), "black_frames": black_share > 0.05, "camera_cuts": len(cuts) >= 2, "blurry": median_sharpness < SHARPNESS_FLOOR,
             "dark": float(np.median(brightness)) < 45.0}
    warnings = []
    if flags["black_frames"]:
        warnings.append(f"{black_share:.0%} of sampled frames are black.")
    if flags["camera_moves"]:
        warnings.append(CAMERA_MOVES)
    elif flags["camera_cuts"]:
        warnings.append(f"{len(cuts)} camera cuts or large camera moves were found. Only a fixed camera is supported; "
                        "tracks and calibration are unreliable across cuts.")
    if flags["blurry"]:
        warnings.append("The footage is soft or out of focus; detections will be less reliable.")
    if flags["dark"]:
        warnings.append("The footage is dark; detections will be less reliable.")
    return {"samples": samples, "black_share": round(black_share, 3), "cut_count": len(cuts), "cut_times_ms": cuts[:50],
            "median_brightness": round(float(np.median(brightness)), 1), "median_sharpness": round(median_sharpness, 1),
            "camera": camera, "flags": flags, "warnings": warnings}


def court_in_frame(homography: list, width: int, height: int) -> dict:
    """Whether the four court corners project inside the image (the full-court-visible check)."""
    from pbml import court

    corners = court.project(np.asarray(homography, dtype=np.float64), court.COURT_POINTS[:4])
    inside = [(0 <= x <= width) and (0 <= y <= height) for x, y in corners]
    return {"corners_in_frame": int(sum(inside)), "full_court_visible": all(inside)}
