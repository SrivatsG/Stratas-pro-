"""Players are followed only once the court is known, unless a person chooses otherwise."""

from conftest import perception_result
from test_one_side import film


def waiting_result() -> dict:
    out = perception_result()
    out["stages"]["players"] = {"status": "waiting", "detail": "waiting for the court", "seconds": 0.0, "model_version": None}
    out["tracks"] = []
    return out


def first_pass(coach, worker, perception, clip) -> str:
    perception.result = waiting_result()
    match_id = coach.new_match()["id"]
    coach.upload(match_id, clip)
    assert worker.run_once() is True
    perception.result = perception_result()
    return match_id


def test_tracking_waits_then_starts_when_the_court_is_saved(coach, worker, perception, video, calibration_body):
    mid = first_pass(coach, worker, perception, video)
    match = coach.get(f"/matches/{mid}").json()
    assert perception.waits == [True] and match["run"]["stages"]["players"]["status"] == "waiting"
    assert "mark the court" in match["status_detail"] and worker.run_once() is False

    assert coach.put(f"/matches/{mid}/calibration", calibration_body).status_code == 200
    assert coach.get(f"/matches/{mid}/status").json()["status"] == "queued"
    assert worker.run_once() is True
    assert perception.waits == [True, False] and perception.homographies[-1] is not None
    assert len(coach.get(f"/matches/{mid}/tracks").json()) == 4
    detail = coach.get(f"/matches/{mid}").json()["status_detail"]
    assert "mark the court" not in detail and "Calibrate the court" not in detail

    coach.put(f"/matches/{mid}/calibration", calibration_body)        # adjusting it later does not start anything
    assert worker.run_once() is False


def test_a_court_marked_before_the_first_pass_needs_one_run(coach, worker, perception, video, calibration_body):
    perception.result = perception_result()
    mid = coach.new_match()["id"]
    coach.put(f"/matches/{mid}/calibration", calibration_body)
    coach.upload(mid, video)
    worker.run_once()
    assert perception.waits == [False] and worker.run_once() is False


def test_a_court_marked_during_the_first_pass_is_picked_up(coach, worker, perception, video, calibration_body, app):
    mid = coach.new_match()["id"]
    coach.upload(mid, video)

    def marked_meanwhile(*args, **kw):
        app.state.worker_context.perception = perception               # the next run is an ordinary one
        assert coach.put(f"/matches/{mid}/calibration", calibration_body).status_code == 200
        return waiting_result()

    app.state.worker_context.perception = marked_meanwhile
    assert worker.run_once() is True
    perception.result = perception_result()
    assert worker.run_once() is True and perception.homographies == [perception.homographies[0]] and perception.homographies[0] is not None


def test_following_without_the_court_is_a_choice_that_is_remembered(coach, worker, perception, video):
    mid = first_pass(coach, worker, perception, video)
    assert coach.post(f"/matches/{mid}/runs", {"without_court": True}).status_code == 201
    worker.run_once()
    assert perception.waits == [True, False] and perception.homographies[-1] is None
    assert len(coach.get(f"/matches/{mid}/tracks").json()) == 4
    coach.post(f"/matches/{mid}/runs")
    worker.run_once()
    assert perception.waits[-1] is False


def test_a_moving_camera_asks_and_starts_once_it_is_said_to_be_still(coach, worker, perception, calibration_body, tmp_path):
    mid = first_pass(coach, worker, perception, film(tmp_path / "pan.mp4", range(0, 360, 30)))
    assert "camera seems to move" in coach.get(f"/matches/{mid}").json()["status_detail"]
    coach.put(f"/matches/{mid}/calibration", calibration_body)
    assert worker.run_once() is False                                  # a court on one frame does not fit the others
    coach.patch(f"/matches/{mid}", {"camera_still": True})
    assert worker.run_once() is True and perception.homographies[-1] is not None
