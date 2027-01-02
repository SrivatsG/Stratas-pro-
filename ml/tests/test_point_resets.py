"""Breaks between points, read from players walking back to the baseline and coming in again."""

from __future__ import annotations

import numpy as np
import pytest

from pbml.components import point_resets as pr

NET = pr.NET_Y_M


def _track(moves: list[tuple[float, float]], x: float = 1.0, far: bool = True, name: str = "a") -> dict:
    """A player whose distance from the net goes through (time, metres) in straight lines, ten positions a second."""
    times, depths = zip(*moves)
    t = np.arange(times[0], times[-1], 0.1)
    y = NET + np.interp(t, times, depths) * (1 if far else -1)
    return {"track_id": name, "points": [{"t_ms": int(round(a * 1000)), "court_xy_m": [x, float(b)]} for a, b in zip(t, y)]}


# at the kitchen until 20 s, walks back by 24 s, waits, comes in from 35 s
RETURNER = [(0, 2.3), (20, 2.3), (24, 7.5), (35, 7.5), (37, 2.3), (60, 2.3)]


def test_a_walk_back_ends_a_point_and_coming_in_shows_the_serve():
    breaks = pr.find_resets([_track(RETURNER)], 60.0)
    assert len(breaks) == 1 and breaks[0]["ended"] and breaks[0]["serve"]
    assert breaks[0]["from_s"] == pytest.approx(20.0, abs=1.0)
    assert breaks[0]["to_s"] == pytest.approx(34.3, abs=1.0)


def test_lobs_and_players_who_stay_back_are_not_breaks():
    lob = [(0, 2.3), (20, 2.3), (21.5, 6.5), (22.5, 6.5), (24, 2.3), (60, 2.3)]
    assert pr.find_resets([_track(lob)], 60.0) == []
    assert pr.find_resets([_track([(0, 7.0), (60, 7.0)])], 60.0) == []
    assert pr.find_resets(None, 60.0) == [] and pr.find_resets([{"points": [{"t_ms": 0, "court_xy_m": None}]}], 60.0) == []


def test_coming_in_is_no_serve_when_the_other_side_is_already_at_the_kitchen():
    others = [_track([(0, 2.2), (60, 2.2)], far=False, x=x, name=str(x)) for x in (-1.0, 1.0)]
    breaks = pr.find_resets([_track(RETURNER), *others], 60.0)
    assert len(breaks) == 1 and breaks[0]["ended"] and not breaks[0]["serve"]


def test_a_spectator_seen_while_the_player_is_lost_does_not_end_the_wait():
    lost = _track(RETURNER)
    lost["points"] = [p for p in lost["points"] if not 28_000 <= p["t_ms"] < 30_000]
    spectator = _track([(28, 0.3), (30, 0.3)], x=4.0, name="s")
    breaks = pr.find_resets([lost, spectator], 60.0)
    assert len(breaks) == 1 and breaks[0]["to_s"] == pytest.approx(34.3, abs=1.0)


def test_the_serving_side_still_waiting_does_not_hide_the_start_of_the_point():
    servers = _track([(0, 2.3), (20, 2.3), (24, 7.0), (45, 7.0), (50, 4.0), (60, 4.0)], far=False, name="b")
    breaks = pr.find_resets([_track(RETURNER), servers], 60.0)
    assert max(b["to_s"] for b in breaks) == pytest.approx(34.3, abs=1.0)
