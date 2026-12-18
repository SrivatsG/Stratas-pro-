"""Upload -> queue -> worker -> the real `pbml.inference` -> database -> report, in one test.

The detector network is replaced by fixed boxes (the trained models have their own tests in ml/tests);
everything else is the production path, including the tracker.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="needs the ML runtime: pip install -e ml[train]")
pytest.importorskip("trackers", reason="needs the ML runtime: pip install -e ml[train]")

from conftest import write_video  # noqa: E402
from pbapi.pipeline.perception import default_perception  # noqa: E402
from pbapi.simulate import IMAGE_H, IMAGE_W, landmarks_px  # noqa: E402


def test_upload_to_report_with_the_real_ml_pipeline(app, coach, worker, tmp_path, monkeypatch):
    from pbml.components import player_detection

    # four "players" standing at fixed places in a 320x240 frame
    boxes = [(40.0, 120.0, 60.0, 180.0), (200.0, 125.0, 222.0, 188.0), (110.0, 40.0, 122.0, 75.0), (190.0, 42.0, 202.0, 78.0)]
    monkeypatch.setattr(player_detection, "build_model", lambda cfg: (torch.nn.Identity(), {"class_index": 0}))
    monkeypatch.setattr(player_detection, "detect_images",
                        lambda model, prep, images, device, min_score=0.05, batch_size=4: [[(b, 0.88) for b in boxes] for _ in images])
    app.state.worker_context.perception = default_perception

    match = coach.new_match()
    mid = match["id"]
    scale_x, scale_y = 320 / IMAGE_W, 240 / IMAGE_H
    landmarks = {k: [x * scale_x, y * scale_y] for k, (x, y) in landmarks_px().items()}
    assert coach.put(f"/matches/{mid}/calibration", {"landmarks": landmarks, "image_width": 320, "image_height": 240}).status_code == 200
    coach.upload(mid, write_video(tmp_path / "match.mp4", seconds=6.0, fps=10))
    assert worker.run_once() is True

    status = coach.get(f"/matches/{mid}/status").json()
    assert status["status"] == "partial", status
    stages = status["run"]["stages"]
    assert stages["players"]["status"] == "done" and "4 tracks" in stages["players"]["detail"]
    assert stages["ball"]["status"] == "skipped" and stages["rallies"]["status"] == "skipped"
    assert status["run"]["model_versions"]["players"] == "rtdetr_v2_r18vd-coco-pretrained"

    tracks = coach.get(f"/matches/{mid}/tracks").json()
    assert len(tracks) == 4 and all(t["coverage"] > 0.9 and t["mean_confidence"] == pytest.approx(0.88) for t in tracks)
    positions = coach.get(f"/matches/{mid}/positions").json()
    assert positions["calibrated"] and all(len(t["court"]) == len(t["points"]) > 50 for t in positions["tracks"])

    # the coach names the players, tags a rally and two shots; metrics use the tracked positions
    order = sorted(positions["tracks"], key=lambda t: t["points"][0][1])            # left to right in the image
    near = [t for t in order if t["points"][0][4] > 150]
    far = [t for t in order if t["points"][0][4] <= 150]
    players = match["players"]
    for track, slot in ((near[0], players["us"][0]), (near[1], players["us"][1]), (far[0], players["them"][0]), (far[1], players["them"][1])):
        assert coach.patch(f"/tracks/{track['track_id']}", {"match_player_id": slot["id"]}).status_code == 200
    coach.post(f"/matches/{mid}/rallies", {"start_ms": 500, "end_ms": 5000, "winner": "us"})
    coach.post(f"/matches/{mid}/events", {"timestamp_ms": 800, "shot_class": "serve", "actor_player_id": players["us"][0]["id"]})
    coach.post(f"/matches/{mid}/events", {"timestamp_ms": 2200, "shot_class": "return", "actor_player_id": players["them"][0]["id"]})

    report = coach.get(f"/matches/{mid}/report").json()
    values = report["metrics"]["values"]
    assert values["sample"]["shots_located"] == 2 and values["quality"]["players_tracked"] == 4
    assert values["contact_zones"]["us"]["all"]["n_contacts"] == 1 and values["contact_zones"]["them"]["all"]["n_contacts"] == 1
    assert report["lineage"]["model_versions"]["players"] == "rtdetr_v2_r18vd-coco-pretrained"
    assert report["lineage"]["input_sha256"] and report["lineage"]["metric_version"] == values["metric_version"]

    # full-rate artifacts were kept in object storage next to the run
    from sqlalchemy import select
    from pbapi.models import Asset
    with app.state.session_factory() as db:
        artifacts = {a.name: a.storage_key for a in db.execute(select(Asset).where(Asset.match_id == mid, Asset.kind == "artifact")).scalars()}
    assert {"tracks.jsonl", "features.npz", "inference.json"} <= set(artifacts)
    assert all(app.state.storage.exists(key) for key in artifacts.values())
