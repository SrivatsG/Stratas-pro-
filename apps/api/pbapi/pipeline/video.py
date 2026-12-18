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


def assess_quality(path: Path, progress: Callable[[float], None] | None = None) -> dict:
    """Sample about one frame a second and flag black footage, camera cuts and blur."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frames <= 0:
            return {"samples": 0, "warnings": ["Footage quality could not be sampled."], "flags": {}}
        step = max(int(round(fps)), frames // MAX_SAMPLES, 1)
        indices = list(range(0, frames, step))[:MAX_SAMPLES]
        brightness, sharpness, cuts, black = [], [], [], 0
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
    flags = {"black_frames": black_share > 0.05, "camera_cuts": len(cuts) >= 2, "blurry": median_sharpness < SHARPNESS_FLOOR,
             "dark": float(np.median(brightness)) < 45.0}
    warnings = []
    if flags["black_frames"]:
        warnings.append(f"{black_share:.0%} of sampled frames are black.")
    if flags["camera_cuts"]:
        warnings.append(f"{len(cuts)} camera cuts or large camera moves were found. Only a fixed camera is supported; "
                        "tracks and calibration are unreliable across cuts.")
    if flags["blurry"]:
        warnings.append("The footage is soft or out of focus; detections will be less reliable.")
    if flags["dark"]:
        warnings.append("The footage is dark; detections will be less reliable.")
    return {"samples": samples, "black_share": round(black_share, 3), "cut_count": len(cuts), "cut_times_ms": cuts[:50],
            "median_brightness": round(float(np.median(brightness)), 1), "median_sharpness": round(median_sharpness, 1),
            "flags": flags, "warnings": warnings}


def court_in_frame(homography: list, width: int, height: int) -> dict:
    """Whether the four court corners project inside the image (the full-court-visible check)."""
    from pbml import court

    corners = court.project(np.asarray(homography, dtype=np.float64), court.COURT_POINTS[:4])
    inside = [(0 <= x <= width) and (0 <= y <= height) for x, y in corners]
    return {"corners_in_frame": int(sum(inside)), "full_court_visible": all(inside)}
