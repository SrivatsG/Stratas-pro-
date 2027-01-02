"""The call into the ML pipeline (`pbml.inference`), kept behind one function so the API runs without it.

`Perception` is any callable with this signature; the worker uses `default_perception`, tests pass
their own. It returns a plain dict:

    video        {"fps", "frame_count", "width", "height"}
    stages       {"calibration" | "players" | "ball" | "rallies" | "shots":
                  {"status": "done" | "skipped" | "failed" | "waiting" (players, for the court), "detail": str, "seconds": float, "model_version": str | None}}
    calibration  {"landmarks": {name: [x, y]}, "frame_ms": int} or None      (only when the court model ran)
    tracks       [{"track_id": str, "model_version": str, "points": [[t_ms, x1, y1, x2, y2, confidence], ...]}]
    ball         {"model_version": str, "points": [[t_ms, x, y, confidence], ...]} or None
    rallies      [{"start_ms", "end_ms", "confidence", "model_version"}]
    events       [{"timestamp_ms", "shot_class", "actor_track_id", "confidence", "image_xy", "model_version"}]
    files        {artifact name: local path}
    device       "cuda" | "cpu";  gpu_seconds: float

`window` (start_ms, end_ms) limits the work to that part of the file; every time returned is a time in the file.
`wait_for_court` holds player tracking back unless the court is given or the court model finds it.
`singles` says there is one player a side, which changes how breaks between points are found.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

STAGES = ("calibration", "players", "ball", "rallies", "shots")


class Perception(Protocol):
    def __call__(self, video_path: Path, *, models_file: Path | None, homography: list | None, out_dir: Path, device: str,
                 progress: Callable[[str, float], None], max_players: int | None = None,
                 window: tuple[int, int | None] | None = None, wait_for_court: bool = False, singles: bool = False) -> dict: ...


def skipped(detail: str) -> dict:
    return {"video": None, "stages": {s: {"status": "skipped", "detail": detail, "seconds": 0.0, "model_version": None} for s in STAGES},
            "calibration": None, "tracks": [], "ball": None, "rallies": [], "events": [], "files": {}, "device": "cpu", "gpu_seconds": 0.0}


def default_perception(video_path: Path, *, models_file: Path | None, homography: list | None, out_dir: Path, device: str,
                       progress: Callable[[str, float], None], max_players: int | None = None,
                       window: tuple[int, int | None] | None = None, wait_for_court: bool = False, singles: bool = False) -> dict:
    try:
        from pbml import inference
    except ImportError as exc:
        return skipped(f"The ML runtime is not installed on this worker ({exc.name or exc}). "
                       'Install it with: pip install -e "ml[train]"')
    return inference.run_video(video_path, models_file=models_file, homography=homography, out_dir=out_dir, device=device,
                               progress=progress, max_players=max_players, window=window, wait_for_court=wait_for_court, singles=singles)
