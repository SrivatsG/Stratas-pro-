"""Frame / clip sampling plans, turned into ffmpeg commands.

- sparse:  one frame every N seconds        -> court keypoints (geometry barely changes)
- uniform: N frames per second               -> player boxes
- windows: dense frames around event times   -> ball, contacts, shot classes
"""

from __future__ import annotations

from pathlib import Path


def plan_sparse(duration_s: float, every_s: float = 10.0) -> list[float]:
    if every_s <= 0:
        raise ValueError("every_s must be positive")
    n = int(duration_s // every_s) + 1
    return [round(i * every_s, 3) for i in range(n) if i * every_s <= duration_s]


def plan_uniform(duration_s: float, fps: float = 1.0) -> list[float]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    return plan_sparse(duration_s, 1.0 / fps)


def plan_windows(event_ms: list[int], before_ms: int = 600, after_ms: int = 600, merge_gap_ms: int = 200,
                 duration_ms: int | None = None) -> list[tuple[int, int]]:
    """Merged [start, end] windows around events, clipped to the video."""
    spans = sorted((max(0, t - before_ms), t + after_ms) for t in event_ms)
    merged: list[list[int]] = []
    for s, e in spans:
        if duration_ms is not None:
            e = min(e, duration_ms)
        if merged and s - merged[-1][1] <= merge_gap_ms:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def ffmpeg_commands(video: Path, out_dir: Path, plan: str, *, every_s: float = 10.0, fps: float = 1.0,
                    windows: list[tuple[int, int]] | None = None, window_fps: float = 30.0) -> list[list[str]]:
    """Commands only; running them is the caller's choice. Frames are named so the
    source timestamp can be recovered from the file name."""
    v, o = str(video), out_dir.as_posix()
    if plan == "sparse":
        return [["ffmpeg", "-hide_banner", "-i", v, "-vf", f"fps=1/{every_s}", "-q:v", "2", f"{o}/sparse_%06d.jpg"]]
    if plan == "uniform":
        return [["ffmpeg", "-hide_banner", "-i", v, "-vf", f"fps={fps}", "-q:v", "2", f"{o}/uniform_%06d.jpg"]]
    if plan == "windows":
        cmds = []
        for i, (s, e) in enumerate(windows or []):
            cmds.append(["ffmpeg", "-hide_banner", "-ss", f"{s / 1000:.3f}", "-to", f"{e / 1000:.3f}", "-i", v,
                         "-vf", f"fps={window_fps}", "-q:v", "2", f"{o}/win{i:04d}_{s:08d}_%04d.jpg"])
        return cmds
    raise ValueError(f"unknown plan: {plan}")
