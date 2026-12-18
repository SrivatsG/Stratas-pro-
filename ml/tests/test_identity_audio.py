"""Clothing descriptions for naming players, and rallies / shot times from paddle sounds."""

from __future__ import annotations

import numpy as np

from pbml.components import audio_contacts as ac
from pbml.components import player_identity as pi


def _frame_with(colours: list[tuple[tuple[int, int, int], tuple[int, int, int]]]) -> tuple[np.ndarray, list[list[float]]]:
    """An RGB frame with one 'person' per (shirt, shorts) colour pair, and their boxes."""
    rng = np.random.default_rng(0)
    frame = rng.integers(90, 110, (480, 640, 3), dtype=np.uint8)
    boxes = []
    for i, (shirt, shorts) in enumerate(colours):
        x1, y1, x2, y2 = 40 + 150 * i, 100, 120 + 150 * i, 400
        h = y2 - y1
        frame[y1 + int(0.18 * h):y1 + int(0.47 * h), x1:x2] = shirt
        frame[y1 + int(0.49 * h):y1 + int(0.67 * h), x1:x2] = shorts
        boxes.append([x1, y1, x2, y2])
    return frame, boxes


def test_same_clothes_are_close_and_different_clothes_are_far():
    white_black, beige_black, black_grey = ((245, 245, 245), (20, 20, 20)), ((200, 180, 140), (20, 20, 20)), ((25, 25, 25), (120, 120, 120))
    f1, b1 = _frame_with([white_black, beige_black, black_grey])
    f2, b2 = _frame_with([black_grey, white_black, beige_black])       # same people, other order, another frame
    d1 = [pi.describe_box(f1, b) for b in b1]
    d2 = [pi.describe_box(f2, b) for b in b2]
    same = [pi.distance(d1[0], d2[1]), pi.distance(d1[1], d2[2]), pi.distance(d1[2], d2[0])]
    different = [pi.distance(d1[0], d1[1]), pi.distance(d1[0], d1[2]), pi.distance(d1[1], d1[2])]
    assert max(same) < 0.1 < min(different)
    assert pi.describe_box(f1, [0, 0, 5, 5]) is None                   # too small to describe


def test_samples_skip_moments_when_two_people_overlap():
    a = {"track_id": "a", "points": [[t, 100, 100, 160, 300, 0.9] for t in range(0, 1000, 100)]}
    b = {"track_id": "b", "points": [[t, 130 if t < 500 else 400, 100, 190 if t < 500 else 460, 300, 0.9] for t in range(0, 1000, 100)]}
    picks = [p for p in pi.pick_samples([a, b], per_track=3) if p[1] == "a"]
    assert picks and all(t >= 500 for t, _, _ in picks)


def _clicks(times: list[float], rate: int = 48000, seconds: float = 40.0, loud: float = 0.8) -> np.ndarray:
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, int(seconds * rate)).astype(np.float32)
    burst = (rng.normal(0, 1, int(0.004 * rate)) * np.exp(-np.arange(int(0.004 * rate)) / (0.001 * rate))).astype(np.float32)
    for t in times:
        i = int(t * rate)
        x[i:i + len(burst)] += loud * burst
    return x


def test_paddle_sounds_make_rallies_without_the_serve_bounces():
    bounces = [2.0, 2.45, 2.9]                       # server bouncing the ball
    rally1 = [4.5, 5.6, 6.8, 7.9, 9.1, 10.2]
    rally2 = [20.0, 21.1, 22.3]
    lone = [33.0]                                     # a single tap between points
    x = _clicks(bounces + rally1 + rally2 + lone)
    sounds = ac.find_sounds(x, 48000)
    found = [s["t"] for s in sounds]
    for t in bounces + rally1 + rally2 + lone:
        assert any(abs(f - t) < 0.02 for f in found), t
    rallies, stats = ac.group_rallies(sounds)
    assert len(rallies) == 2
    assert [round(h["t"], 1) for h in rallies[0]["hits"]] == [round(t, 1) for t in rally1]
    assert stats["serve_bounces"] == 3 and stats["lone"] == 1
    assert rallies[0]["start_s"] < rally1[0] < rallies[0]["end_s"] and rallies[0]["end_s"] > rally1[-1]
