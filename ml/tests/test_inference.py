"""Whole-video inference and the CVAT importer, on synthetic video with known answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the train extra: pip install -e ml[train]")
cv2 = pytest.importorskip("cv2", reason="needs the train extra: pip install -e ml[train]")

import synth  # noqa: E402

from pbml import cli, court, cvat, features, inference  # noqa: E402
from pbml.components import (ball_tracking, contact_spotting, court_calibration, player_detection, rally_segmentation,  # noqa: E402
                             shot_classification)
from pbml.datasets import BallClip, CourtSample, DetectionSample, TrackClip, read_labels  # noqa: E402

QUICK = {"patience": 0, "warmup_steps": 10, "workers": 0}
SYNTH_CLASSES = ["serve", "return", "dink", "drive", "lob", "volley", "unknown"]
CPU = torch.device("cpu")


def write_video(path: Path, frames, fps: float, size: tuple[int, int]) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def match_video(tmp_path: Path, seed: int = 11, n_rallies: int = 3, size: tuple[int, int] = (640, 360)):
    """A simulated match rendered as a video, with its true camera, boxes, rallies and events."""
    w, h = size
    rng = np.random.default_rng(seed)
    mf, rallies, events = synth.simulate_match(rng, n_rallies=n_rallies, size=size)
    boxes = mf.players_box * np.array([w, h, w, h])
    feet = np.stack([(boxes[..., 0] + boxes[..., 2]) / 2, boxes[..., 3]], axis=-1).reshape(-1, 2)
    hom, _ = court.fit_homography(mf.players_xy.reshape(-1, 2)[::7], feet[::7])
    background = synth.draw_court(rng, w, h, hom)

    def frames():
        for t in range(len(mf)):
            img = background.copy()
            for k in range(4):
                synth.draw_player(img, tuple(boxes[t, k]), synth.PLAYER_COLOURS[k])
            if mf.ball_conf[t] > 0:
                synth.draw_ball(img, mf.ball_xy[t, 0] * w, mf.ball_xy[t, 1] * h)
            yield img

    path = write_video(tmp_path / "match.mp4", frames(), mf.fps, size)
    return path, mf, boxes, hom, rallies, events


# ---------- small pieces ----------

def test_video_frames_grid(tmp_path):
    frames = [np.full((48, 64, 3), 10 * i, dtype=np.uint8) for i in range(20)]
    path = write_video(tmp_path / "v.mp4", frames, 20.0, (64, 48))
    video = inference.VideoFrames(path, target_fps=10)
    assert (video.step, video.fps, len(video), video.width, video.height) == (2, 10.0, 10, 64, 48)
    assert [video.time_ms(i) for i in (0, 1, 9)] == [0, 100, 900]
    levels = [float(video.read(i).mean()) for i in range(len(video))]
    assert all(abs(level - 20 * i) < 6 for i, level in enumerate(levels))      # every second source frame, in order
    assert abs(float(video.read(8).mean()) - 160) < 6                           # a recent frame again, without re-reading
    assert abs(float(video.read(2).mean()) - 40) < 6                            # going back re-seeks
    sampled = video.sample(4)
    assert [i for i, _ in sampled] == [0, 3, 6, 9] and abs(float(video.read(0).mean())) < 6
    full = inference.VideoFrames(path)
    assert full.step == 1 and len(full) == 20
    video.close(), full.close()
    with pytest.raises(ValueError):
        inference.VideoFrames(tmp_path / "missing.mp4")


def test_models_file(tmp_path):
    assert inference.load_models_file(None)["player_detection"] == "pretrained"
    ckpt = tmp_path / "runs" / "best.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"weights")
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"ball_tracking": "runs/best.pt", "player_detection": "pretrained", "options": {"target_fps": 15}}))
    models = inference.load_models_file(path)
    assert models["ball_tracking"] == ckpt.resolve() and models["options"]["target_fps"] == 15 and models["options"]["batch_size"] == 4
    assert inference.version_of("ball_tracking", ckpt).startswith("ball_tracking@") and len(inference.version_of("ball_tracking", ckpt)) == 26
    assert inference.version_of("player_detection", "pretrained") == inference.PRETRAINED_VERSION
    path.write_text(json.dumps({"ball_traking": "runs/best.pt"}))
    with pytest.raises(ValueError, match="unknown entries"):
        inference.load_models_file(path)
    path.write_text(json.dumps({"ball_tracking": "runs/missing.pt"}))
    with pytest.raises(FileNotFoundError):
        inference.load_models_file(path)
    path.write_text(json.dumps({"options": {"speed": 2}}))
    with pytest.raises(ValueError, match="unknown options"):
        inference.load_models_file(path)


def test_track_records_add_court_positions():
    hom = synth.camera_homography(np.random.default_rng(0), 640, 360)
    foot = court.project(hom, np.array([[1.0, 3.0]]))[0]
    tracks = [{"track_id": "7", "points": [[0, foot[0] - 10, foot[1] - 50, foot[0] + 10, foot[1], 0.9]]}]
    with_court = inference.track_records(tracks, hom)[0]["points"][0]
    assert with_court["court_xy_m"] == pytest.approx([1.0, 3.0], abs=1e-6) and with_court["t_ms"] == 0
    assert inference.track_records(tracks, None)[0]["points"][0]["court_xy_m"] is None


# ---------- the full chain ----------

def test_run_video_end_to_end(tmp_path, monkeypatch, make_ctx, timeline_data):
    """Real tracker, real timeline models and real file handling; the detector is replaced by the true boxes."""
    video_path, truth, boxes, hom, true_rallies, true_events = match_video(tmp_path)
    rally = rally_segmentation.train(make_ctx("rally_segmentation", timeline_data, {"train": {**QUICK, "epochs": 8, "ema_decay": 0.9},
                                                                                      "model": {"crop_s": 40.0}}))
    contact = contact_spotting.train(make_ctx("contact_spotting", timeline_data, {"train": {**QUICK, "epochs": 20, "ema_decay": 0.95}}))
    shot = shot_classification.train(make_ctx("shot_classification", timeline_data,
                                              {"classes": SYNTH_CLASSES, "train": {**QUICK, "epochs": 30}, "model": {"type": "lgbm"},
                                               "imbalance": {"min_train_count": 5}}))
    seen = {"frames": 0}

    def fake_detect(model, prep, images, device, min_score=0.05, batch_size=4):
        out = []
        for _ in images:
            t = min(seen["frames"], len(boxes) - 1)
            out.append([(tuple(float(v) for v in boxes[t, k]), 0.9) for k in range(4)])
            seen["frames"] += 1
        return out

    w, h = 640, 360
    true_ball = [[int(truth.t_ms[t]), float(truth.ball_xy[t, 0] * w), float(truth.ball_xy[t, 1] * h), 0.9]
                 for t in range(len(truth)) if truth.ball_conf[t] > 0]
    ball_file = tmp_path / "ball.pt"
    ball_file.write_bytes(b"stand-in for a ball checkpoint")
    monkeypatch.setattr(player_detection, "build_model", lambda cfg: (torch.nn.Identity(), {"class_index": 0}))
    monkeypatch.setattr(player_detection, "detect_images", fake_detect)
    monkeypatch.setattr(inference, "track_ball", lambda video, checkpoint, device, stride, progress: true_ball)
    models = {"player_detection": "pretrained", "ball_tracking": ball_file, "rally_segmentation": Path(rally["checkpoint"]),
              "contact_spotting": Path(contact["checkpoint"]), "shot_classification": Path(shot["checkpoint"]), "options": {}}
    calls: list[str] = []
    out = tmp_path / "out"
    result = inference.run_video(video_path, models=models, homography=hom.tolist(), out_dir=out, device="cpu",
                                 progress=lambda stage, fraction: calls.append(stage))

    stages = result["stages"]
    assert stages["calibration"]["status"] == "skipped" and "saved for this match" in stages["calibration"]["detail"]
    assert stages["players"]["status"] == "done" and stages["rallies"]["status"] == "done" and stages["shots"]["status"] == "done", stages
    assert stages["ball"]["status"] == "done" and result["ball"]["model_version"].startswith("ball_tracking@")
    assert result["video"]["frame_count"] == len(truth) and abs(seen["frames"] - len(truth)) <= 4
    assert {"calibration", "players", "ball", "rallies"} <= set(calls)

    assert len(result["tracks"]) == 4
    for track in result["tracks"]:
        assert len(track["points"]) >= 0.95 * len(truth) and track["model_version"] == inference.PRETRAINED_VERSION
        assert all(len(p) == 6 for p in track["points"][:5])

    # rallies: every true rally is found within 1.5 s at both ends
    found = [(r["start_ms"], r["end_ms"]) for r in result["rallies"]]
    assert len(found) == len(true_rallies), (found, true_rallies)
    for (s, e), t in zip(found, true_rallies):
        assert abs(s - t["start_ms"]) <= 1500 and abs(e - t["end_ms"]) <= 1500
    assert all(0 < r["confidence"] <= 1 and r["model_version"].startswith("rally_segmentation@") for r in result["rallies"])

    # shots: most true contacts are found close in time, with the right hitter track
    events = result["events"]
    slot_of_track = features.MatchFeatures.load(out / "features.npz").track_slots
    matched = hitter_ok = 0
    for t in true_events:
        near = [e for e in events if abs(e["timestamp_ms"] - t["timestamp_ms"]) <= 200]
        if near:
            matched += 1
            best = min(near, key=lambda e: abs(e["timestamp_ms"] - t["timestamp_ms"]))
            if best["actor_track_id"] is not None and slot_of_track.get(best["actor_track_id"]) == int(t["actor_track_id"][1]):
                hitter_ok += 1
    assert matched >= 0.6 * len(true_events), (matched, len(true_events), len(events))
    assert hitter_ok >= 0.8 * matched
    assert all(e["shot_class"] in SYNTH_CLASSES and 0 <= e["confidence"] <= 1 and e["model_version"].startswith("shot_classification@")
               for e in events)
    assert [e["timestamp_ms"] for e in events] == sorted(e["timestamp_ms"] for e in events)

    assert all(e["image_xy"] is None or (0 <= e["image_xy"][0] <= w and 0 <= e["image_xy"][1] <= h) for e in events)
    assert sum(e["image_xy"] is not None for e in events) >= 0.5 * len(events)
    for name in ("tracks.jsonl", "ball.jsonl", "features.npz", "rallies.jsonl", "events.jsonl", "inference.json"):
        assert (out / name).is_file() and name in result["files"]
    first = json.loads((out / "tracks.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert {"track_id", "points", "model_version"} <= first.keys() and first["points"][0]["court_xy_m"] is not None
    json.dumps(result["stages"]), json.dumps(result["rallies"]), json.dumps(result["events"])   # the worker stores these as JSON


def test_timeline_without_ball_says_so(tmp_path, monkeypatch, make_ctx, timeline_data):
    video_path, truth, boxes, hom, _, _ = match_video(tmp_path, n_rallies=1)
    rally = rally_segmentation.train(make_ctx("rally_segmentation", timeline_data, {"train": {**QUICK, "epochs": 1}, "model": {"crop_s": 40.0}}))
    monkeypatch.setattr(player_detection, "build_model", lambda cfg: (torch.nn.Identity(), {"class_index": 0}))
    monkeypatch.setattr(player_detection, "detect_images", lambda model, prep, images, device, min_score=0.05, batch_size=4:
                        [[(tuple(float(v) for v in boxes[0, k]), 0.9) for k in range(4)] for _ in images])
    result = inference.run_video(video_path, models={"player_detection": "pretrained", "rally_segmentation": Path(rally["checkpoint"]),
                                                     "options": {}}, homography=hom.tolist(), out_dir=tmp_path / "o", device="cpu")
    assert result["stages"]["rallies"]["status"] == "done" and "no ball track" in result["stages"]["rallies"]["detail"]
    assert result["stages"]["shots"]["detail"] == "no contact model configured"


def test_run_video_without_calibration_still_tracks(tmp_path, monkeypatch):
    video_path, truth, boxes, _, _, _ = match_video(tmp_path, n_rallies=1)
    counter = {"n": 0}

    def fake_detect(model, prep, images, device, min_score=0.05, batch_size=4):
        rows = []
        for _ in images:
            t = min(counter["n"], len(boxes) - 1)
            rows.append([(tuple(float(v) for v in boxes[t, k]), 0.8) for k in range(4)])
            counter["n"] += 1
        return rows

    monkeypatch.setattr(player_detection, "build_model", lambda cfg: (torch.nn.Identity(), {"class_index": 0}))
    monkeypatch.setattr(player_detection, "detect_images", fake_detect)
    result = inference.run_video(video_path, models={"player_detection": "pretrained", "options": {"target_fps": 15}}, out_dir=tmp_path / "o",
                                 device="cpu")
    assert result["video"]["frame_step"] == 2 and result["stages"]["players"]["status"] == "done" and len(result["tracks"]) == 4
    # the painted lines give a court to check, but it is only offered: nothing is worked out from it
    assert "check it and save it" in result["stages"]["calibration"]["detail"] and result["stages"]["calibration"]["status"] == "skipped"
    assert len(result["court_suggestion"]["landmarks"]) >= 6 and result["calibration"] is None
    # no trained timeline models: the paddle-sound fallback is tried, and says why it could not run on a silent clip
    assert result["stages"]["rallies"]["detail"].startswith("no rally or contact model configured")
    assert "no audio track" in result["stages"]["rallies"]["detail"] and result["stages"]["rallies"]["status"] == "skipped"
    assert "features.npz" not in result["files"] and result["rallies"] == [] and result["events"] == []
    record = json.loads((tmp_path / "o" / "tracks.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["points"][0]["court_xy_m"] is None

    # asked to wait for the court: nobody is followed, and the stage says why
    held = inference.run_video(video_path, models={"player_detection": "pretrained", "options": {"target_fps": 15}}, out_dir=tmp_path / "w",
                               device="cpu", wait_for_court=True)
    assert held["stages"]["players"]["status"] == "waiting" and held["tracks"] == []


def test_run_video_with_small_real_vision_models(tmp_path, make_ctx, court_data, detection_data, clip_data):
    """Court, detector and ball checkpoints through the video path (barely trained: this checks the plumbing, not accuracy)."""
    court_ckpt = court_calibration.train(make_ctx("court_calibration", court_data, {
        "model": {"backbone": "resnet18", "pretrained": False, "input_size": [96, 160], "decoder_channels": 32},
        "train": {**QUICK, "epochs": 1, "batch_size": 8, "ema_decay": 0.0, "lr": 0.002}}))["checkpoint"]
    det_ckpt = player_detection.train(make_ctx("player_detection", detection_data, {
        "model": {"hf_config": synth.TINY_RTDETR, "input_size": 160},
        "train": {**QUICK, "epochs": 1, "batch_size": 8, "accumulate": 1, "ema_decay": 0.0, "lr": 0.001, "backbone_lr_mult": 1.0}}))["checkpoint"]
    ball_ckpt = ball_tracking.train(make_ctx("ball_tracking", clip_data, {
        "model": {"base_channels": 4, "frame_width": 160, "crop": [64, 96], "sigma": 1.5},
        "train": {**QUICK, "epochs": 1, "batch_size": 8, "accumulate": 1, "ema_decay": 0.0}, "eval": {"match_radius_px": 48.0}}))["checkpoint"]
    video_path, truth, *_ = match_video(tmp_path, n_rallies=1, size=(320, 192))
    models_file = tmp_path / "models.json"
    models_file.write_text(json.dumps({"court_calibration": court_ckpt, "player_detection": det_ckpt, "ball_tracking": ball_ckpt,
                                       "options": {"target_fps": 10, "court_frames": 5}}), encoding="utf-8")
    result = inference.run_video(video_path, models_file=models_file, out_dir=tmp_path / "out", device="cpu")
    stages = result["stages"]
    assert stages["players"]["status"] == "done" and stages["players"]["model_version"].startswith("player_detection@")
    assert stages["ball"]["status"] == "done" and result["ball"]["model_version"].startswith("ball_tracking@")
    assert all(len(p) == 4 and 0 <= p[1] <= 320 and 0 <= p[2] <= 192 for p in result["ball"]["points"])
    assert stages["calibration"]["status"] in {"done", "failed"} and stages["calibration"]["model_version"].startswith("court_calibration@")
    if stages["calibration"]["status"] == "done":
        assert len(result["calibration"]["landmarks"]) >= 4
    else:
        assert "by hand" in stages["calibration"]["detail"] and result["calibration"] is None
    assert result["video"]["frame_step"] == 3 and result["video"]["frame_count"] == (len(truth) + 2) // 3
    assert result["gpu_seconds"] == 0.0 and result["device"] == "cpu"


def test_cli_infer(tmp_path, monkeypatch, capsys):
    video_path, truth, boxes, hom, _, _ = match_video(tmp_path, n_rallies=1)
    monkeypatch.setattr(player_detection, "build_model", lambda cfg: (torch.nn.Identity(), {"class_index": 0}))
    monkeypatch.setattr(player_detection, "detect_images", lambda model, prep, images, device, min_score=0.05, batch_size=4:
                        [[(tuple(float(v) for v in boxes[0, k]), 0.9) for k in range(4)] for _ in images])
    calibration = tmp_path / "cal.json"
    calibration.write_text(json.dumps({"homography": hom.tolist()}), encoding="utf-8")
    code = cli.main(["infer", "--video", str(video_path), "--out", str(tmp_path / "out"), "--calibration", str(calibration), "--device", "cpu"])
    text = capsys.readouterr().out
    assert code == 0 and "players      done" in text and "features.npz" in text and (tmp_path / "out" / "tracks.jsonl").is_file()


# ---------- CVAT import ----------

VIDEO_XML = """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <meta><task><size>4</size></task></meta>
  <track id="0" label="player" source="manual">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="10.0" ytl="20.0" xbr="40.0" ybr="90.0" z_order="0"/>
    <box frame="1" outside="0" occluded="1" keyframe="1" xtl="12.0" ytl="20.0" xbr="42.0" ybr="90.0" z_order="0"/>
    <box frame="2" outside="1" occluded="0" keyframe="1" xtl="12.0" ytl="20.0" xbr="42.0" ybr="90.0" z_order="0"/>
  </track>
  <track id="1" label="player" source="manual">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="100.0" ytl="30.0" xbr="130.0" ybr="95.0" z_order="0">
      <attribute name="player">maya</attribute>
    </box>
    <box frame="1" outside="0" occluded="0" keyframe="1" xtl="101.0" ytl="30.0" xbr="131.0" ybr="95.0" z_order="0">
      <attribute name="player">maya</attribute>
    </box>
  </track>
  <track id="2" label="ball" source="manual">
    <points frame="0" outside="0" occluded="0" keyframe="1" points="55.5,60.25" z_order="0"/>
    <points frame="1" outside="0" occluded="1" keyframe="1" points="57.0,61.0" z_order="0"/>
    <points frame="2" outside="1" occluded="0" keyframe="1" points="57.0,61.0" z_order="0"/>
  </track>
  <track id="3" label="spectator" source="manual">
    <box frame="0" outside="0" occluded="0" keyframe="1" xtl="1.0" ytl="1.0" xbr="5.0" ybr="9.0" z_order="0"/>
  </track>
</annotations>
"""


def _frames(folder: Path, n: int) -> None:
    for i in range(n):
        synth.save_rgb(folder / f"{i:05d}.png", np.zeros((96, 160, 3), dtype=np.uint8))


def test_cvat_video_export(tmp_path, capsys):
    dataset = tmp_path / "ds"
    _frames(dataset / "clips" / "m01_r1", 4)
    xml = tmp_path / "annotations.xml"
    xml.write_text(VIDEO_XML, encoding="utf-8")
    export = cvat.CvatExport(xml)
    assert export.size == 4 and export.labelled_frames("tracks") == [0, 1] and export.labelled_frames("ball") == [0, 1, 2]

    rows = cvat.convert(export, "tracks", item_id="m01", dataset_dir=dataset, frames="clips/m01_r1", fps=30.0)
    clip = TrackClip.model_validate(rows[0])
    assert clip.clip_id == "m01_m01_r1" and len(clip.boxes) == 4
    assert {b.player for b in clip.boxes} == {"t0", "maya"}                 # the attribute overrides the track id; spectators are ignored
    assert [b.box for b in clip.boxes if b.frame == 1 and b.player == "t0"] == [(12.0, 20.0, 42.0, 90.0)]

    ball = BallClip.model_validate(cvat.convert(export, "ball", item_id="m01", dataset_dir=dataset, frames="clips/m01_r1", fps=30.0)[0])
    assert [(p.frame, p.vis) for p in ball.ball] == [(0, "visible"), (1, "occluded"), (2, "out")] and (ball.ball[0].x, ball.ball[0].y) == (55.5, 60.25)

    players = cvat.convert(export, "players", item_id="m01", dataset_dir=dataset, frames="clips/m01_r1", every=1)
    assert [DetectionSample.model_validate(r).image for r in players] == ["clips/m01_r1/00000.png", "clips/m01_r1/00001.png"]
    assert len(players[0]["boxes"]) == 2

    with pytest.raises(ValueError, match="--fps"):
        cvat.convert(export, "tracks", item_id="m01", dataset_dir=dataset, frames="clips/m01_r1")
    with pytest.raises(ValueError, match="no 'court'"):
        cvat.convert(export, "court", item_id="m01", dataset_dir=dataset, frames="clips/m01_r1")
    _frames(dataset / "short", 2)
    with pytest.raises(ValueError, match="only 2 frames"):
        cvat.convert(export, "ball", item_id="m01", dataset_dir=dataset, frames="short", fps=30.0)
    with pytest.raises(FileNotFoundError):
        cvat.convert(export, "ball", item_id="m01", dataset_dir=dataset, frames="nowhere", fps=30.0)

    # through the command line, twice: --replace keeps one copy
    args = ["import-cvat", "--xml", str(xml), "--kind", "ball", "--dataset", str(dataset), "--item-id", "m01", "--frames", "clips/m01_r1",
            "--fps", "30"]
    assert cli.main(args) == 0 and cli.main(args + ["--replace"]) == 0
    assert "now has 1" in capsys.readouterr().out and len(read_labels(dataset, BallClip)) == 1
    assert cli.main(["import-cvat", "--xml", str(xml), "--kind", "tracks", "--dataset", str(dataset), "--item-id", "m01",
                     "--frames", "clips/m01_r1", "--fps", "30", "--replace"]) == 0
    lines = (dataset / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2                                                   # a tracks row does not replace the ball row


def test_cvat_image_export_for_court(tmp_path):
    dataset = tmp_path / "ds"
    _frames(dataset / "frames" / "m02", 3)
    names = court.LANDMARK_NAMES
    shapes = "".join(f'<points label="{n}" occluded="{1 if i == 5 else 0}" source="manual" points="{10 + i}.0,{20 + i}.5" z_order="0"/>'
                     for i, n in enumerate(names[:8]))
    xml = tmp_path / "court.xml"
    xml.write_text(f'<annotations><image id="0" name="00000.png" width="160" height="96">{shapes}</image>'
                   f'<image id="2" name="00002.png" width="160" height="96"><points label="{names[0]}" occluded="0" points="1.0,2.0"/></image>'
                   "</annotations>", encoding="utf-8")
    rows = cvat.convert(cvat.CvatExport(xml), "court", item_id="m02", dataset_dir=dataset, frames="frames/m02")
    assert len(rows) == 1                                                    # the frame with one landmark is not enough to use
    sample = CourtSample.model_validate(rows[0])
    assert sample.image == "frames/m02/00000.png" and sample.keypoints[0] == (10.0, 20.5, 2) and sample.keypoints[5] == (15.0, 25.5, 1)
    assert sample.keypoints[8] == (0.0, 0.0, 0)                              # not labelled = outside the frame
    not_cvat = tmp_path / "other.xml"
    not_cvat.write_text("<root/>", encoding="utf-8")
    with pytest.raises(ValueError, match="not a CVAT"):
        cvat.CvatExport(not_cvat)


def test_video_frames_window(tmp_path):
    frames = [np.full((48, 64, 3), 10 * i, dtype=np.uint8) for i in range(20)]
    path = write_video(tmp_path / "w.mp4", frames, 10.0, (64, 48))
    whole, part = inference.VideoFrames(path), inference.VideoFrames(path, window=(500, 1500))
    assert part.n == 10 and part.time_ms(0) == 0
    for i in (0, 4, 9, 2):                               # forwards, then back
        assert abs(float(part.read(i).mean()) - float(whole.read(5 + i).mean())) < 3
    assert [i for i, _ in part.sample(3)][0] == 0 and abs(float(part.read(0).mean()) - 50) < 6
    assert inference.VideoFrames(path, window=(500, None)).n == 15
    with pytest.raises(ValueError):
        inference.VideoFrames(path, window=(5000, None))


def test_times_in_a_part_are_times_in_the_file():
    result = {"tracks": [{"points": [[0, 1, 2, 3, 4, 0.9]]}], "ball": {"points": [[10, 5, 5, 0.5]]}, "rallies": [{"start_ms": 1, "end_ms": 2}],
              "events": [{"timestamp_ms": 3}], "calibration": {"frame_ms": 4}, "court_suggestion": {"frame_ms": 5}}
    inference._shift(result, 1000)
    assert result["tracks"][0]["points"] == [[1000, 1, 2, 3, 4, 0.9]] and result["ball"]["points"][0][0] == 1010
    assert result["rallies"] == [{"start_ms": 1001, "end_ms": 1002}] and result["events"][0]["timestamp_ms"] == 1003
    assert result["calibration"]["frame_ms"] == 1004 and result["court_suggestion"]["frame_ms"] == 1005
