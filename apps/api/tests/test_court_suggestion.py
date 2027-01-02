"""A court found from its lines is offered to the coach; nothing uses it until they save it."""

import pytest

from pbapi import calibration as calib
from pbml import court
from test_court_first import waiting_result


@pytest.fixture()
def found(calibration_body):
    fitted = calib.fit(calibration_body["landmarks"], 1280, 720)
    return {"landmarks": calibration_body["landmarks"], "homography": fitted["homography"], "frame_ms": 1200, "score": 0.9, "agree": 6, "frames": 7,
            "version": "court-lines-test"}


def processed(coach, worker, perception, clip, found, **match) -> str:
    perception.result = {**waiting_result(), "court_suggestion": found}
    mid = coach.new_match(**match)["id"]
    coach.upload(mid, clip)
    assert worker.run_once() is True
    return mid


def test_the_coach_confirms_a_court_that_was_found(coach, worker, perception, video, found, calibration_body):
    mid = processed(coach, worker, perception, video, found)
    out = coach.get(f"/matches/{mid}/calibration").json()
    assert out["calibration"] is None and coach.get(f"/matches/{mid}").json()["calibration"] is None      # offered, not applied
    offer = out["suggestion"]
    assert offer["landmarks"] == found["landmarks"] and offer["frame_ms"] == 1200 and len(offer["lines"]) == 9
    assert (offer["agree"], offer["frames"]) == (6, 7) and offer["image_width"] == perception.result["video"]["width"]
    assert "Check it in Setup" in coach.get(f"/matches/{mid}").json()["status_detail"]
    assert worker.run_once() is False                                  # the players still wait

    saved = coach.put(f"/matches/{mid}/calibration", {**calibration_body, "landmarks": offer["landmarks"]}).json()["calibration"]
    assert saved["source"] == "manual" and coach.get(f"/matches/{mid}/calibration").json()["suggestion"] is None
    assert worker.run_once() is True and perception.homographies[-1] is not None


def test_no_court_found_offers_nothing(coach, worker, perception, video):
    mid = processed(coach, worker, perception, video, None)
    assert coach.get(f"/matches/{mid}/calibration").json()["suggestion"] is None


def test_the_filmed_half_is_called_near(found):
    class OneSide:
        view, camera_unsteady = "one_side", False

    h = found["homography"]
    far_half = {n: [float(v) for v in court.project(h, [[x, y]])[0]] for n, x, y in court.LANDMARKS if n.startswith("far_")}
    offer = calib.suggestion(OneSide, {**found, "landmarks": far_half, "image_width": 1280, "image_height": 720})
    assert set(offer["landmarks"]) == {n.replace("far_", "near_") for n in far_half}
    assert offer["landmarks"]["near_left_corner"] == far_half["far_right_corner"]
    fitted = calib.fit(offer["landmarks"], 1280, 720)
    assert fitted["mean_m"] < 0.01 and calib.court_lines_image(fitted["homography"])[0][0] == pytest.approx(offer["lines"][0][0], abs=0.5)

    class Moving(OneSide):
        camera_unsteady = True

    assert calib.suggestion(Moving, {**found, "image_width": 1280, "image_height": 720}) is None
