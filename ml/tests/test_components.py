"""End-to-end tests of each component on synthetic data with known answers.

The default run uses small CPU jobs. `pytest --runslow` adds the tests that train the vision
models properly (minutes; much faster with a GPU).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the train extra: pip install -e ml[train]")
pytest.importorskip("cv2", reason="needs the train extra: pip install -e ml[train]")

import synth  # noqa: E402

from pbml import cli, features, metrics  # noqa: E402
from pbml.components import (ball_tracking, contact_spotting, court_calibration, player_detection, player_tracking,  # noqa: E402
                             rally_segmentation, shot_classification)
from pbml.datasets import TrackClip, read_labels  # noqa: E402

GPU = "cuda" if torch.cuda.is_available() else "cpu"
QUICK = {"patience": 0, "warmup_steps": 10, "workers": 0}
SYNTH_CLASSES = ["serve", "return", "dink", "drive", "lob", "volley", "unknown"]


# ---------- timeline models (small enough to train properly on a CPU) ----------

def test_rally_segmentation_learns(make_ctx, timeline_data):
    ctx = make_ctx("rally_segmentation", timeline_data, {"train": {**QUICK, "epochs": 8, "ema_decay": 0.9}, "model": {"crop_s": 40.0}})
    result = rally_segmentation.train(ctx)
    assert result["best"] >= 0.95
    report = rally_segmentation.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["boundary_f1"] >= 0.9 and report["start"]["mean_abs_error_ms"] <= 500
    assert report["threshold"] == result["metrics"]["threshold"] and report["threshold_tuned_here"] is False
    with pytest.raises(PermissionError):
        rally_segmentation.evaluate(ctx, Path(result["checkpoint"]), "gold", "report")


def test_rally_decoding():
    t_ms = np.arange(0, 20000, 100)
    prob = np.zeros(len(t_ms))
    prob[20:80] = 0.9      # 2.0 s .. 8.0 s
    prob[85:120] = 0.9     # 8.5 s .. 12.0 s: gap of 0.5 s, merged
    prob[150:155] = 0.9    # 0.5 s blip, dropped
    decode = {"smooth_ms": 0, "min_rally_ms": 1500, "merge_gap_ms": 1500}
    assert rally_segmentation.decode_rallies(prob, t_ms, 0.5, decode) == [(2000, 12000)]
    assert rally_segmentation.decode_rallies(np.zeros(len(t_ms)), t_ms, 0.5, decode) == []


def test_contact_spotting_learns(make_ctx, timeline_data):
    ctx = make_ctx("contact_spotting", timeline_data, {"train": {**QUICK, "epochs": 20, "ema_decay": 0.95}})
    result = contact_spotting.train(ctx)
    report = contact_spotting.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["f1"] >= 0.9 and report["hitter_accuracy"] >= 0.95
    assert report["mean_abs_error_ms"] <= 33                       # better than one frame at 30 fps
    model, meta = contact_spotting.load_model(Path(result["checkpoint"]), torch.device("cpu"))
    root, _ = timeline_data
    contacts = contact_spotting.predict_contacts(model, meta, features.MatchFeatures.load(root / "features" / "m00.npz"), torch.device("cpu"))
    assert len(contacts) > 10 and all(0 <= c["slot"] < 4 and c["t_ms"] >= 0 for c in contacts)
    assert [c["t_ms"] for c in contacts] == sorted(c["t_ms"] for c in contacts)


def test_contact_targets_follow_a_slot_permutation():
    out = contact_spotting._permute_target({"hitter": np.array([0, 3, contact_spotting.NO_HITTER, 2])}, [2, 3, 0, 1])
    assert out["hitter"].tolist() == [2, 1, contact_spotting.NO_HITTER, 0]   # teams swapped: old slot 0 is now slot 2


@pytest.mark.parametrize("model_type", ["lgbm", "temporal"])
def test_shot_classification_learns(make_ctx, timeline_data, model_type):
    ctx = make_ctx("shot_classification", timeline_data,
                   {"classes": SYNTH_CLASSES, "train": {**QUICK, "epochs": 30}, "model": {"type": model_type},
                    "imbalance": {"min_train_count": 5}})   # lobs are rare here (about a dozen); volleys never occur
    result = shot_classification.train(ctx)
    assert result["model_type"] == model_type and result["demoted_classes"] == ["volley"]
    # the gold split here has only two or three lobs, so one miss moves macro-F1 a lot; the
    # network gets a looser bar than the trees on this tiny dataset
    floor = 0.9 if model_type == "lgbm" else 0.8
    assert result["metrics"]["macro_f1"] >= floor
    report = shot_classification.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["macro_f1"] >= floor and report["ece"] <= 0.08 and report["unknown_rate"] <= 0.15
    assert report["per_class"]["serve"]["recall"] >= 0.9 and report["per_class"]["dink"]["recall"] >= 0.9
    assert report["per_class"]["volley"]["support"] == 0 and "unknown" not in report["per_class"]
    lo, hi = report["macro_f1_ci95"]
    assert lo <= report["macro_f1"] <= hi
    # the same classifier through the inference entry point
    clf = shot_classification.ShotClassifier(Path(result["checkpoint"]), torch.device("cpu"))
    root, _ = timeline_data
    row = json.loads((root / "labels.jsonl").read_text(encoding="utf-8").splitlines()[0])
    mf = features.MatchFeatures.load(root / row["features"])
    events = sorted(row["events"], key=lambda e: e["timestamp_ms"])[:6]
    contacts = [{"t_ms": e["timestamp_ms"], "slot": mf.track_slots[e["actor_track_id"]], "shot_index": i + 1} for i, e in enumerate(events)]
    out = clf.classify(mf, contacts)
    assert [o["shot_class"] for o in out[:2]] == ["serve", "return"] and all(0 < o["confidence"] <= 1 for o in out)


def test_shot_scoring_matches_the_reference_metric():
    classes = ["a", "b", "c", "unknown"]
    rng = np.random.default_rng(0)
    true = rng.integers(0, 4, 300)
    pred = rng.integers(0, 4, 300)
    ref = metrics.classification_report([classes[i] for i in true], [classes[i] for i in pred], labels=classes[:3])
    assert shot_classification.macro_f1_fast(true, pred, [0, 1, 2]) == pytest.approx(ref["macro_f1"], abs=1e-4)
    prob = np.array([[0.9, 0.05, 0.03, 0.02], [0.4, 0.3, 0.2, 0.1], [0.1, 0.1, 0.1, 0.7]])
    names, conf, arg = shot_classification.predict_names(prob, classes, abstain=0.6)
    assert names == ["a", "unknown", "unknown"] and arg.tolist() == [0, 0, 3] and conf[1] == pytest.approx(0.4)
    assert shot_classification.demote_rare(["a"] * 30 + ["b"] * 5, classes, 20) == ["b", "c"]


def test_shot_window_is_side_invariant(timeline_data):
    """The same shot seen from the far side must give the same court features as from the near side."""
    root, _ = timeline_data
    mf = features.MatchFeatures.load(root / "features" / "m00.npz")
    cfg = {**shot_classification.MODEL_DEFAULTS, "use_pose": False}
    from pbml.court import COURT_LENGTH_M
    flipped = features.MatchFeatures(mf.fps, mf.t_ms, np.stack([-mf.players_xy[..., 0], COURT_LENGTH_M - mf.players_xy[..., 1]], axis=-1),
                                     mf.players_box, mf.ball_xy, mf.ball_conf, None, mf.track_slots)
    t_ms = float(mf.t_ms[len(mf) // 2])
    a, ctx_a = shot_classification.window(mf, t_ms, 0, cfg, 3, 0.5, 0.6)
    b, ctx_b = shot_classification.window(flipped, t_ms, 0, cfg, 3, 0.5, 0.6)
    assert a.shape == (37, shot_classification.BASE_CHANNELS)
    assert np.allclose(a[:, :10], b[:, :10], atol=1e-4, equal_nan=True)   # hitter, partner and opponents in court space
    assert ctx_a[0] != ctx_b[0] and np.allclose(ctx_a[1:], ctx_b[1:], atol=1e-4)
    # a video recorded at another frame rate gives a window of the same length and nearly the same content
    slow, _ = shot_classification.window(mf.decimate(15.0), t_ms, 0, cfg, 3, 0.5, 0.6)
    assert slow.shape == a.shape
    assert np.nanmax(np.abs(slow[:, :2] - a[:, :2])) < 0.1                 # hitter position, in court half-widths


# ---------- player tracking ----------

def test_tracking_sweep_and_gate(make_ctx, clip_data):
    ctx = make_ctx("player_tracking", clip_data, {"detector": {"checkpoint": "labels"}, "sweep": {"stitch_max_gap_s": [0.0, 2.0]}})
    result = player_tracking.train(ctx)
    assert result["trials"] == 2 and result["best"] >= 0.98
    report = player_tracking.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["id_switches_per_10_rallies"] <= 1 and report["track_coverage"] >= 0.95 and report["detector"] == "labels"
    ctx.cfg["detector"]["checkpoint"] = None
    with pytest.raises(ValueError, match="detector.checkpoint"):
        player_tracking.train(ctx)


def test_stitching_recovers_a_lost_player(make_ctx, clip_data):
    root, _ = clip_data
    ctx = make_ctx("player_tracking", clip_data)
    clip = read_labels(root, TrackClip)[0]
    dets = player_tracking.clip_detections(ctx, [clip], {"checkpoint": "labels", "batch_size": 4})[clip.clip_id]
    gap = [[r for j, r in enumerate(rows) if not (j == 0 and 8 <= f < 20)] for f, rows in enumerate(dets)]  # player 0 unseen for 12 frames
    scores = {}
    for stitch in (0.0, 2.0):
        params = {**player_tracking.TRACKER_DEFAULTS, "lost_track_buffer_s": 0.1, "stitch_max_gap_s": stitch}
        scores[stitch] = player_tracking.summarise([player_tracking.score_clip(clip, player_tracking.track_clip(gap, clip.fps, params), 0.5)])
    assert scores[2.0]["track_coverage"] >= scores[0.0]["track_coverage"] and scores[2.0]["idf1"] > scores[0.0]["idf1"]
    assert scores[2.0]["id_switches"] == 0


def test_idf1_hand_worked():
    clip = TrackClip(item_id="x", clip_id="x", frames="f", fps=30, boxes=[{"frame": f, "player": "a", "box": [0, 0, 10, 10]} for f in range(4)])
    box = (0.0, 0.0, 10.0, 10.0)
    # one player, two track fragments: IDTP 2, IDFP 2, IDFN 2 -> IDF1 0.5, one switch, full coverage
    split = player_tracking.summarise([player_tracking.score_clip(clip, {1: [(0, box), (1, box)], 2: [(2, box), (3, box)]}, 0.5)])
    assert (split["idf1"], split["id_switches"], split["track_coverage"]) == (0.5, 1, 1.0)
    whole = player_tracking.summarise([player_tracking.score_clip(clip, {7: [(f, box) for f in range(4)]}, 0.5)])
    assert (whole["idf1"], whole["id_switches_per_10_rallies"]) == (1.0, 0.0)
    assert player_tracking.keep_longest({1: [(0, box)] * 3, 2: [(0, box)], 3: [(0, box)] * 2}, 2).keys() == {1, 3}


# ---------- vision models: quick CPU runs that prove the plumbing ----------

def test_court_calibration_runs_on_cpu(make_ctx, court_data):
    cfg = {"model": {"backbone": "resnet18", "pretrained": False, "input_size": [96, 160], "decoder_channels": 32},
           "train": {**QUICK, "epochs": 2, "batch_size": 8, "ema_decay": 0.0, "lr": 0.002}}
    ctx = make_ctx("court_calibration", court_data, cfg)
    result = court_calibration.train(ctx)
    assert Path(result["checkpoint"]).exists() and (ctx.out_dir / "last.pt").exists() and (ctx.out_dir / "metrics.jsonl").exists()
    report = court_calibration.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["n_frames"] == 10 and 0.0 <= report["calibrated_rate"] <= 1.0 and report["score_px"] > 0
    # starting a new run from that checkpoint
    ctx2 = make_ctx("court_calibration", court_data, {**cfg, "model": {**cfg["model"], "init": result["checkpoint"]}})
    ctx2.out_dir = ctx.out_dir / "from_init"
    assert Path(court_calibration.train(ctx2)["checkpoint"]).parent == ctx2.out_dir


def test_court_scoring_with_perfect_and_missing_keypoints(court_data):
    from pbml.datasets import CourtSample

    root, _ = court_data
    samples = [s for s in read_labels(root, CourtSample) if s.item_id in ("m00", "m01")]
    kps = np.array([[[x, y, 0.9] for x, y, _ in s.keypoints] for s in samples])
    eval_cfg = dict(court_calibration.EVAL_DEFAULTS)
    perfect = court_calibration.score_predictions(samples, kps, eval_cfg)
    assert perfect["mean_px"] < 0.01 and perfect["calibrated_rate"] == 1.0 and perfect["n_points"] == 120
    blind = kps.copy()
    blind[:5, :, 2] = 0.0                       # the first video: nothing found in any frame
    half = court_calibration.score_predictions(samples, blind, eval_cfg)
    assert half["calibrated_rate"] == 0.5 and half["failed_frames"] == 5 and half["score_px"] == pytest.approx(50.0, abs=0.1)
    per_frame = court_calibration.score_predictions(samples, kps, {**eval_cfg, "mode": "per_frame"})
    assert per_frame["mean_px"] < 0.01


def test_player_detection_runs_offline_on_cpu(make_ctx, detection_data):
    cfg = {"model": {"hf_config": synth.TINY_RTDETR, "input_size": 160},
           "train": {**QUICK, "epochs": 1, "batch_size": 8, "accumulate": 1, "ema_decay": 0.0, "lr": 0.001, "backbone_lr_mult": 1.0}}
    ctx = make_ctx("player_detection", detection_data, cfg)
    result = player_detection.train(ctx)
    report = player_detection.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["n_boxes"] == 48 and report["threshold_source"] == "checkpoint" and 0.0 <= report["ap50"] <= 1.0
    model, meta = player_detection.load_model(Path(result["checkpoint"]), torch.device("cpu"))
    out = player_detection.detect_images(model, meta["preprocessing"], [np.zeros((90, 160, 3), np.uint8)] * 3, torch.device("cpu"))
    assert len(out) == 3 and all(0 <= b[0] < b[2] <= 160 and 0 <= b[1] < b[3] <= 90 for rows in out for b, _ in rows)


def test_detection_scoring_tunes_threshold_only_when_asked(detection_data):
    from pbml.datasets import DetectionSample

    root, _ = detection_data
    samples = read_labels(root, DetectionSample)[:6]
    perfect = [[(tuple(b), 0.9) for b in s.boxes] + [((0.0, 0.0, 5.0, 5.0), 0.3)] for s in samples]   # plus one weak false alarm each
    tuned = player_detection.score_detections(samples, perfect, {"iou": 0.5}, None)
    assert tuned["threshold_tuned_here"] and 0.3 < tuned["score_threshold"] <= 0.9 and tuned["f1"] == 1.0
    fixed = player_detection.score_detections(samples, perfect, {"iou": 0.5}, 0.2)
    assert not fixed["threshold_tuned_here"] and fixed["recall"] == 1.0 and fixed["precision"] == pytest.approx(0.8)


def test_ball_tracking_runs_on_cpu(make_ctx, clip_data):
    cfg = {"model": {"base_channels": 4, "frame_width": 160, "crop": [64, 96], "sigma": 1.5},
           "train": {**QUICK, "epochs": 1, "batch_size": 8, "accumulate": 1, "ema_decay": 0.0}, "eval": {"match_radius_px": 48.0}}
    ctx = make_ctx("ball_tracking", clip_data, cfg)
    result = ball_tracking.train(ctx)
    report = ball_tracking.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["n_frames"] == 60 and report["threshold"] == result["metrics"]["threshold"] and report["reference_width"] == 1920
    root, _ = clip_data
    assert (root / ".cache" / "background").is_dir()


def test_ball_scoring_and_inference_window_cover_every_frame(clip_data):
    from pbml.datasets import BallClip, list_frames

    records = [{"visible": True, "score": 0.9, "dist": 2.0}, {"visible": True, "score": 0.9, "dist": 40.0},
               {"visible": True, "score": 0.1, "dist": 1.0}, {"visible": False, "score": 0.8, "dist": None},
               {"visible": False, "score": 0.05, "dist": None}]
    r = ball_tracking.score_records(records, {"match_radius_px": 12.0}, 0.5)
    # 3 visible balls, 3 detections, 1 of them in the right place
    assert (r["tp"], r["detections"], r["recall"], r["precision"], r["localisation_mean_px"]) == (1, 3, 0.3333, 0.3333, 2.0)
    root, _ = clip_data
    clip = read_labels(root, BallClip)[0]
    frames = list_frames(root, clip)[:8]
    model = ball_tracking.BallNet(9, 3, 4).eval()
    cfg = {**ball_tracking.MODEL_DEFAULTS, "frame_width": 160, "background": False}
    for stride in (1, 3):
        preds = ball_tracking.predict_clip(model, cfg, frames, None, torch.device("cpu"), stride)
        assert len(preds) == 8 and all(p is not None and 0 <= p[0] <= 320 and 0 <= p[1] <= 192 for p in preds)
    with pytest.raises(ValueError):
        ball_tracking.predict_clip(model, cfg, frames[:2], None, torch.device("cpu"))


# ---------- command line ----------

def test_cli_train_evaluate_and_gate(tmp_path, clip_data, capsys):
    root, split = clip_data
    common = ["--component", "player_tracking", "--data", str(root), "--splits", str(split), "--device", "cpu"]
    out = tmp_path / "run"
    assert cli.main(["train", *common, "--out", str(out), "--no-mlflow", "--set", "detector.checkpoint=labels",
                     "--set", "sweep={stitch_max_gap_s: [2.0]}"]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["lineage"]["config_hash"] and summary["lineage"]["split_sha256"] and (out / "run.json").exists()
    assert cli.main(["evaluate", *common, "--checkpoint", str(out / "tracker.json"), "--split", "gold", "--gate"]) == 0
    assert "RELEASE GATE PASSED" in capsys.readouterr().out
    report = json.loads((out / "report-gold.json").read_text(encoding="utf-8"))
    # the same report fails a gate it cannot meet, with the documented exit code
    strict = tmp_path / "strict.yaml"
    strict.write_text("component: player_tracking\ngates:\n  track_coverage: {op: '>', value: 1.5}\n", encoding="utf-8")
    assert report["track_coverage"] <= 1.0
    assert cli.main(["gates", "--config", str(strict), "--metrics", str(out / "report-gold.json")]) == 2
    with pytest.raises(SystemExit):
        cli.main(["evaluate", *common, "--checkpoint", str(out / "missing.json"), "--split", "val"])


def test_cli_features(tmp_path, capsys):
    tracks = tmp_path / "tracks.jsonl"
    rows = [{"track_id": f"t{k}", "points": [{"t_ms": t, "bbox_xyxy": [100 * k, 100, 100 * k + 40, 260], "court_xy_m": [k - 1.5, 2 if k < 2 else 11]}
                                              for t in (0, 100, 200)]} for k in range(4)]
    tracks.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ball = tmp_path / "ball.jsonl"
    ball.write_text(json.dumps({"t_ms": 100, "x": 320, "y": 180, "confidence": 0.8}) + "\n", encoding="utf-8")
    out = tmp_path / "f.npz"
    assert cli.main(["features", "--tracks", str(tracks), "--ball", str(ball), "--fps", "10", "--frames", "3", "--width", "640",
                     "--height", "360", "--out", str(out)]) == 0
    mf = features.MatchFeatures.load(out)
    assert len(mf) == 3 and sorted(mf.track_slots.values()) == [0, 1, 2, 3] and mf.ball_xy[1].tolist() == [0.5, 0.5]
    assert "4 of 4 tracks" in capsys.readouterr().out


# ---------- slow: train the vision models properly ----------

@pytest.mark.slow
def test_court_calibration_learns(make_ctx, court_data):
    cfg = {"model": {"backbone": "resnet18", "pretrained": False, "input_size": [192, 320], "decoder_channels": 64},
           "train": {**QUICK, "epochs": 40, "batch_size": 8, "lr": 0.002, "backbone_lr_mult": 1.0, "warmup_steps": 20, "ema_decay": 0.9},
           "augment": {"scale": [0.9, 1.1], "translate": 0.04}}
    ctx = make_ctx("court_calibration", court_data, cfg, device=GPU)
    result = court_calibration.train(ctx)
    report = court_calibration.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["calibrated_rate"] == 1.0 and report["mean_px"] < 1.0 and report["max_px"] < 3.0


@pytest.mark.slow
def test_player_detection_fine_tunes_the_pretrained_model(make_ctx, detection_data):
    cfg = {"train": {**QUICK, "epochs": 6, "accumulate": 1, "warmup_steps": 20, "ema_decay": 0.98}}
    ctx = make_ctx("player_detection", detection_data, cfg, device=GPU)
    try:
        baseline = player_detection.evaluate(ctx, "pretrained", "val")
    except OSError as e:
        pytest.skip(f"pretrained weights not available offline: {e}")
    result = player_detection.train(ctx)
    report = player_detection.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["recall"] >= 0.95 and report["precision"] >= 0.90 and report["ap50"] > baseline["ap50"]


@pytest.mark.slow
def test_ball_tracking_learns(make_ctx, tmp_path_factory):
    root = tmp_path_factory.mktemp("ball_slow")
    names = ["train"] * 8 + ["val"] * 2 + ["gold"] * 2
    split = synth.make_clip_dataset(root, {f"m{i:02d}": s for i, s in enumerate(names)}, clips_per_item=2, n_frames=36)
    cfg = {"model": {"base_channels": 12, "frame_width": 320, "crop": [128, 192], "sigma": 2.0},
           "train": {**QUICK, "epochs": 10, "batch_size": 8, "accumulate": 1, "lr": 0.002, "warmup_steps": 30, "ema_decay": 0.95},
           "eval": {"match_radius_px": 24.0}}
    ctx = make_ctx("ball_tracking", (root, split), cfg, device=GPU)
    result = ball_tracking.train(ctx)
    report = ball_tracking.evaluate(ctx, Path(result["checkpoint"]), "gold", "gate")
    assert report["recall"] >= 0.9 and report["precision"] >= 0.9 and report["localisation_mean_px"] <= 6
