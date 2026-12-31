"""One-sided footage and cameras that move."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from sqlalchemy import select

from pbapi.models import Match, Track
from pbapi.pipeline import video as footage

from conftest import perception_result


def film(path, offsets, people: bool = True, seconds_each: float = 1.0):
    """A textured scene seen through a window placed at `offsets` (pixels), one second each, with someone running through it."""
    rng = np.random.default_rng(3)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (600, 1400), dtype=np.uint8), (0, 0), 3)
    scene = cv2.cvtColor(cv2.normalize(scene, None, 30, 220, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    n = 0
    for dx in offsets:
        for _ in range(int(10 * seconds_each)):
            frame = scene[100:460, 300 + dx:940 + dx].copy()
            if people:
                x = 40 + (n * 13) % 520
                cv2.rectangle(frame, (x, 120), (x + 70, 330), (200, 60, 30), -1)
            writer.write(frame)
            n += 1
    writer.release()
    return path


def matched(coach, worker, clip, **over) -> dict:
    match = coach.new_match(**over)
    coach.upload(match["id"], clip)
    assert worker.run_once() is True
    return coach.get(f"/matches/{match['id']}").json()


ONE_SIDE = {"view": "one_side", "team_us": [{"name": "Ana Lim"}, {"name": "Ben Roy"}],
            "team_them": [{"name": "Cy Dale", "in_view": False}, {"name": "Di Fox", "in_view": False}]}


# ---------- the camera ----------

def test_still_and_moving_cameras_are_told_apart(tmp_path):
    still = footage.assess_quality(film(tmp_path / "still.mp4", [0] * 12))
    assert still["camera"]["moved"] is False and footage.CAMERA_MOVES not in still["warnings"]
    panned = footage.assess_quality(film(tmp_path / "pan.mp4", range(0, 360, 30)))
    assert panned["camera"]["moved"] is True and footage.CAMERA_MOVES in panned["warnings"]
    bumped = footage.assess_quality(film(tmp_path / "bump.mp4", [0] * 8 + [40] * 4))
    assert bumped["camera"]["moved"] is True
    # someone steadying the phone in the first second does not spoil the rest
    settled = footage.assess_quality(film(tmp_path / "settle.mp4", [60] + [0] * 14))
    assert settled["camera"]["moved"] is False


def test_too_little_to_see_is_not_called_movement(tmp_path):
    path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(80):
        writer.write(np.full((240, 320, 3), 128, dtype=np.uint8))
    writer.release()
    assert footage.assess_quality(path)["camera"]["moved"] is None


def test_moving_camera_turns_positions_off_until_a_person_says_otherwise(coach, worker, perception, calibration_body, tmp_path, app):
    clip = film(tmp_path / "pan.mp4", range(0, 360, 30))
    match = coach.new_match()
    mid = match["id"]
    assert coach.put(f"/matches/{mid}/calibration", calibration_body).status_code == 200
    perception.result = perception_result()
    coach.upload(mid, clip)
    worker.run_once()
    got = coach.get(f"/matches/{mid}").json()
    assert got["camera_moved"] is True and got["camera_unsteady"] is True
    assert "camera moves" in got["status_detail"] and "Calibrate the court" not in got["status_detail"]
    assert perception.homographies == [None]            # so nobody is dropped as "off court"
    track = coach.get(f"/matches/{mid}/tracks").json()[0]
    coach.patch(f"/tracks/{track['id']}", {"match_player_id": match["players"]["us"][0]["id"]})
    values = coach.get(f"/matches/{mid}/metrics").json()["values"]
    assert values["quality"]["camera_moved"] is True and values["quality"]["players_tracked"] == 0 and values["occupancy"]["players"] == {}
    assert coach.get(f"/matches/{mid}/positions").json()["calibrated"] is False

    fixed = coach.patch(f"/matches/{mid}", {"camera_still": True}).json()
    assert fixed["camera_moved"] is True and fixed["camera_unsteady"] is False
    assert coach.get(f"/matches/{mid}/metrics").json()["values"]["quality"]["players_tracked"] == 1
    assert coach.get(f"/matches/{mid}/positions").json()["calibrated"] is True
    coach.post(f"/matches/{mid}/runs")
    worker.run_once()                                   # the person's word survives processing again
    assert perception.homographies[-1] is not None
    assert "camera moves" not in coach.get(f"/matches/{mid}").json()["status_detail"]


# ---------- one side ----------

def test_one_side_needs_someone_in_view(coach):
    r = coach.post(f"/workspaces/{coach.ws}/matches", {
        "rights_confirmed": True, "view": "one_side", "team_us": [{"name": "A", "in_view": False}, {"name": "B", "in_view": False}],
        "team_them": [{"name": "C", "in_view": False}, {"name": "D", "in_view": False}]})
    assert r.status_code == 422 and "at least one player" in r.json()["detail"]
    full = coach.new_match(team_them=[{"name": "C", "in_view": False}, {"name": "D"}])     # whole court: everyone counts
    assert all(p["in_view"] for t in full["players"].values() for p in t)


def test_only_visible_players_are_followed_and_named(coach, worker, perception, video, app):
    result = perception_result(n_tracks=3)
    perception.result = result
    got = matched(coach, worker, video, **ONE_SIDE)
    assert perception.max_players == [2] and [p["in_view"] for p in got["players"]["them"]] == [False, False]
    mid = got["id"]
    tracks = coach.get(f"/matches/{mid}/tracks").json()
    ana, ben = got["players"]["us"]
    assert coach.patch(f"/tracks/{tracks[0]['id']}", {"match_player_id": ana["id"]}).status_code == 200
    r = coach.post(f"/matches/{mid}/tracks/name-all")
    assert r.status_code == 422 and "Ben Roy" in r.json()["detail"] and "Cy Dale" not in r.json()["detail"]
    coach.patch(f"/tracks/{tracks[1]['id']}", {"match_player_id": ben["id"]})
    r = coach.post(f"/matches/{mid}/tracks/name-all")
    assert "Still missing" not in r.text                # the two opponents are not asked for (this test's tracks have no clothing)


def test_naming_a_hidden_player_brings_them_into_view(coach, worker, perception, video):
    perception.result = perception_result(n_tracks=3)
    got = matched(coach, worker, video, **ONE_SIDE)
    track = coach.get(f"/matches/{got['id']}/tracks").json()[2]
    cy = got["players"]["them"][0]
    assert coach.patch(f"/tracks/{track['id']}", {"match_player_id": cy["id"]}).status_code == 200
    assert coach.get(f"/matches/{got['id']}").json()["players"]["them"][0]["in_view"] is True


def test_changing_the_view_later(coach, worker, perception, video):
    perception.result = perception_result()
    got = matched(coach, worker, video)
    assert perception.max_players == [4]
    ids = [p["id"] for p in got["players"]["us"]]
    r = coach.patch(f"/matches/{got['id']}", {"view": "one_side", "players_in_view": ids}).json()
    assert [p["in_view"] for p in r["players"]["them"]] == [False, False]
    assert coach.patch(f"/matches/{got['id']}", {"players_in_view": ["someone-else"]}).status_code == 422
    assert coach.patch(f"/matches/{got['id']}", {"players_in_view": []}).status_code == 422
    history = coach.get(f"/matches/{got['id']}/history").json()[0]["detail"]["changed"]
    assert history["view"] == {"from": "full", "to": "one_side"}
    coach.post(f"/matches/{got['id']}/runs")
    worker.run_once()
    assert perception.max_players == [4, 2]


def test_one_side_stats_leave_the_unseen_half_out(coach, worker, perception, video, calibration_body, app):
    """Positions past the net are a guess when only the near half was filmed; unseen opponents have no dink count, not zero."""
    from pbapi.analytics import service
    from pbml import court

    got = matched(coach, worker, video, **ONE_SIDE)
    mid = got["id"]
    near = {k: v for k, v in calibration_body["landmarks"].items() if k.startswith("near_")}
    saved = coach.put(f"/matches/{mid}/calibration", calibration_body | {"landmarks": near})
    assert saved.status_code == 200 and saved.json()["calibration"]["n_points"] == 6
    h = np.array(saved.json()["calibration"]["homography"])

    def box(t, x, y):
        u, v = court.project(h, [[x, y]])[0]
        return [t, u - 20, v - 100, u + 20, v, 0.9]

    with app.state.session_factory() as db:
        match = db.execute(select(Match).where(Match.id == mid)).scalar_one()
        points = [box(t * 100, 1.0, 2.0) for t in range(60)] + [box(6000 + t * 100, 1.0, 11.0) for t in range(60)]
        db.add(Track(match_id=mid, label="1", match_player_id=match.players_in_view[0].id, assigned_by="person", start_ms=0, end_ms=11900,
                     n_points=120, mean_confidence=0.9, coverage=1.0, model_version="t", points=points))
        db.commit()
        data = service.load_match_data(db, match)
        kept = data.positions[match.players_in_view[0].id]
        assert len(kept) == 60 and kept[:, 2] == pytest.approx(2.0, abs=0.05)
        assert data.teams_out_of_view == {"them"}
    coach.post(f"/matches/{mid}/rallies", {"start_ms": 0, "end_ms": 5000, "winner": "us"})
    dinks = coach.get(f"/matches/{mid}/metrics").json()["values"]["dinks_per_rally"]
    assert dinks["them"] == {"value": None, "n": 0, "insufficient": True}
