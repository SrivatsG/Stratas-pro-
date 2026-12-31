"""Clothing descriptions for naming players, and rallies / shot times from paddle sounds."""

from __future__ import annotations

import numpy as np
import pytest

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


def _hits(times, db=30.0):
    return [{"t": float(t), "db": db} for t in times]


def test_rally_ends_follow_live_play_and_odd_rallies_are_tagged():
    step = ac.DEFAULTS["live_step_s"]
    duration = 90.0
    live = np.zeros(int(duration / step) + 1, bool)
    live[int(13.0 / step):int(16.0 / step)] = True      # soft dinks go on for 3 s after the last loud hit at 13 s
    live[int(30.0 / step):int(40.0 / step)] = True      # play looks live for a long time: capped at last hit + 4 s
    live[int(50.0 / step):int(56.0 / step)] = True      # live up to the next rally: stops 2 s before its first hit
    sounds = _hits([0.6, 1.5,                           # the video starts mid-point
                    10, 11, 12, 13, 30, 31, 50, 51, 56.5, 57.5,
                    70, 71, 75, 76,                     # a 4 s silence inside: maybe two points
                    88.5, 89.2])                        # runs past the end of the file
    rallies, stats = ac.group_rallies(sounds, live=live, duration_s=duration)
    by_first = {round(r["hits"][0]["t"], 1): r for r in rallies}
    assert by_first[10.0]["end_s"] == pytest.approx(16.5, abs=0.15)          # 16 s live + 0.5 s pad
    assert by_first[30.0]["end_s"] == pytest.approx(35.0, abs=0.15)          # last hit 31 + 4
    assert by_first[50.0]["end_s"] == pytest.approx(54.5, abs=0.15)          # next rally at 56.5 - 2
    assert by_first[56.5]["end_s"] == pytest.approx(58.5, abs=0.05)          # not live: last hit + 1 s, unchanged
    assert by_first[0.6]["tags"] == [ac.TAG_CUT_START]
    assert by_first[70.0]["tags"] == [ac.TAG_TWO_POINTS]
    assert by_first[88.5]["tags"] == [ac.TAG_CUT_END] and by_first[88.5]["end_s"] <= duration
    assert by_first[10.0]["tags"] == [] and stats["tagged_two_points"] == 1
    # without a live-play track nothing moves
    plain, _ = ac.group_rallies(sounds, duration_s=duration)
    assert {round(r["hits"][0]["t"], 1): round(r["end_s"], 2) for r in plain}[10.0] == 14.0


def _player(xs, ys, t0, t1):
    pts, t = [], t0
    k = 0
    while t < t1:
        pts.append({"t_ms": int(round(t * 1000)), "court_xy_m": [float(xs(k)), float(ys(k))]})
        t += 0.1
        k += 1
    return pts


def test_live_play_reads_movement_and_distance_from_the_net():
    net = ac.NET_Y_M
    tracks = []
    for i, (x0, y0, yb) in enumerate([(-1.5, net - 1.5, 0.3), (1.5, net - 1.5, 0.3), (-1.5, net + 1.5, 13.1), (1.5, net + 1.5, 13.1)]):
        # 0-10 s: at the kitchen, darting side to side (live); 10-20 s: standing still at the baseline (dead)
        live_part = _player(lambda k, x0=x0: x0 + 0.3 * np.sin(2.1 * k), lambda k, y0=y0: y0, 0.0, 10.0)
        dead_part = _player(lambda k, x0=x0: x0, lambda k, yb=yb: yb, 10.0, 20.0)
        tracks.append({"track_id": str(i), "points": live_part + dead_part})
    live = ac.live_play([], tracks, 20.0)
    step = ac.DEFAULTS["live_step_s"]
    assert live[int(2 / step):int(8 / step)].all()
    assert not live[int(12 / step):int(18 / step)].any()
    assert ac.live_play([], None, 20.0) is None
    assert ac.live_play([], [{"points": [{"t_ms": 0, "court_xy_m": None}] * 5}], 20.0) is None


def test_bounces_inside_a_rally_are_dropped_by_their_sound():
    hit = {"db": 30.0, "rise_db": 28.0, "body_db": 11.0}
    bounce = {"db": 22.5, "rise_db": 5.0, "body_db": -5.0}
    assert ac.hit_score(hit) > 0.5 > ac.DEFAULTS["min_hit_score"] > ac.hit_score(bounce)
    assert ac.hit_score({"t": 1.0, "db": 30.0}) is None
    rally = {"start_s": 0.5, "end_s": 6.0, "hits": [{"t": 1.0, **hit}, {"t": 2.0, **bounce}, {"t": 3.0, **hit}, {"t": 4.0, "db": 25.0}]}
    assert ac.drop_bounces([rally]) == 1
    assert [h["t"] for h in rally["hits"]] == [1.0, 3.0, 4.0]          # a sound without a description is kept
    assert (rally["start_s"], rally["end_s"]) == (0.5, 6.0)
    short = {"hits": [{"t": 1.0, **bounce}, {"t": 2.0, **bounce}]}
    assert ac.drop_bounces([short]) == 0 and len(short["hits"]) == 2   # never below two hits
    assert ac.drop_bounces([{"hits": [{"t": 1.0, **bounce}] * 3 + [{"t": 4.0, **hit}] * 2}], {"min_hit_score": 0}) == 0
