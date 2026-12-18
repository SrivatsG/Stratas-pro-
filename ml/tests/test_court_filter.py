"""The court-area filter: with a calibration, people off court never become player tracks."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from pbml import court
from pbml.components import player_tracking as pt

# A camera behind the near baseline: the court is a trapezoid in a 1920x1080 frame.
_IMAGE_CORNERS = np.array([[300, 1000], [1600, 1000], [750, 400], [1150, 400]], dtype=np.float64)
H, _ = court.fit_homography(court.COURT_POINTS[:4], _IMAGE_CORNERS)


def box_at(x_m: float, y_m: float, height_px: float = 150.0) -> tuple[float, float, float, float]:
    """A person's box whose feet stand at court position (x_m, y_m)."""
    u, v = court.project(H, np.array([[x_m, y_m]]))[0]
    return (u - height_px / 5, v - height_px, u + height_px / 5, v)


def test_on_court_margins():
    params = pt.TRACKER_DEFAULTS
    side, end = params["court_margin_side_m"], params["court_margin_end_m"]
    half = court.COURT_WIDTH_M / 2
    cases = {
        (0.0, 3.0): True,                                  # near court
        (1.0, 11.0): True,                                 # far court
        (half + side - 0.2, 5.0): True,                    # just outside the sideline
        (-half - side - 0.5, 5.0): False,                  # on the bench beside the court
        (0.0, -end + 0.3): True,                           # deep behind the near baseline
        (0.0, court.COURT_LENGTH_M + end + 2.0): False,    # well behind the far baseline
    }
    boxes = np.array([box_at(x, y) for x, y in cases])
    assert on_list(boxes) == list(cases.values())


def on_list(boxes: np.ndarray) -> list[bool]:
    p = pt.TRACKER_DEFAULTS
    return [bool(v) for v in pt.on_court(boxes, H, p["court_margin_side_m"], p["court_margin_end_m"])]


def test_points_above_the_horizon_are_never_on_court():
    # The vanishing line of this camera is above the far baseline; a box ending in the sky maps
    # behind the camera (or to a huge distance) and must not count as on court.
    sky = np.array([[900.0, 0.0, 960.0, 60.0], [0.0, 0.0, 50.0, 5.0]])
    assert on_list(sky) == [False, False]
    assert pt.on_court(np.zeros((0, 4)), H, 1.5, 3.5).shape == (0,)


def _session(frames: int = 300) -> list[list[tuple[tuple[float, float, float, float], float]]]:
    """Four players whose detections drop out for > 2 s at a time (so their tracks fragment),
    plus three spectators sitting still beside the court in every frame."""
    players = [(-1.5, 1.0), (1.5, 1.5), (-1.0, 11.5), (1.2, 12.0)]
    spectators = [(-6.5, 4.0), (-6.5, 5.0), (-6.6, 6.0)]
    rng = np.random.default_rng(0)
    detections = []
    for f in range(frames):
        rows = []
        for i, (x, y) in enumerate(players):
            if (f + 25 * i) % 130 < 60:                    # visible 60 frames, then gone 70 (2.3 s)
                dx = 0.6 * np.sin(f / 15 + i)
                rows.append((box_at(x + dx, y + 0.3 * np.cos(f / 20 + i)), 0.9))
        for x, y in spectators:
            rows.append((box_at(x + rng.normal(0, 0.01), y), 0.85))
        detections.append(rows)
    return detections


def _feet_x(tracks: pt.Tracks) -> list[float]:
    xs = []
    for rows in tracks.values():
        boxes = np.array([b for _, b in rows])
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
        xs.append(float(np.median(court.image_to_court(H, feet)[:, 0])))
    return xs


def test_without_calibration_spectators_win_with_it_players_do():
    detections, fps = _session(), 30.0
    params = dict(pt.TRACKER_DEFAULTS)
    bench = -court.COURT_WIDTH_M / 2 - params["court_margin_side_m"]

    uncalibrated = pt.track_clip(detections, fps, params)
    assert sum(x < bench for x in _feet_x(uncalibrated)) >= 3       # the failure seen on real footage

    calibrated = pt.track_clip(detections, fps, params, homography=H)
    assert calibrated and all(x > bench for x in _feet_x(calibrated))


def test_court_filter_counts_dropped():
    detections = _session(30)
    kept, dropped = pt.court_filter(detections, H, pt.TRACKER_DEFAULTS)
    assert dropped == 3 * 30
    assert sum(len(r) for r in kept) == sum(len(r) for r in detections) - dropped


def test_max_players_is_a_limit_per_moment_not_per_video():
    box = (0.0, 0.0, 10.0, 10.0)
    span = lambda a, b: [(f, box) for f in range(a, b)]
    tracks = {1: span(0, 50), 2: span(0, 40), 3: span(60, 100), 4: span(30, 70), 5: span(45, 55)}
    kept = pt.keep_longest(tracks, 2)
    # longest first: 1 and 2 kept; 3 kept (nothing else after frame 50); 4 would make three tracks
    # at frames 30-39 -> dropped; 5 overlaps only track 1 -> kept
    assert set(kept) == {1, 2, 3, 5}
    frames = defaultdict(int)
    for rows in kept.values():
        for f, _ in rows:
            frames[f] += 1
    assert max(frames.values()) <= 2
