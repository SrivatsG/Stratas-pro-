"""Unit tests for the shared training code: geometry, data rules, augmentation, imbalance, the loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the train extra: pip install -e ml[train]")
pytest.importorskip("cv2", reason="needs the train extra: pip install -e ml[train]")

import torch.nn.functional as F  # noqa: E402

from pbml import court, datasets, engine, features, imaging, imbalance, metrics, runlog  # noqa: E402
from pbml.components import COMPONENTS  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


# ---------- court geometry ----------

def test_court_landmarks_match_the_rulebook():
    pts = dict(zip(court.LANDMARK_NAMES, court.COURT_POINTS))
    assert court.NUM_LANDMARKS == 12
    assert pts["far_right_corner"] == pytest.approx([3.048, 13.4112])
    assert pts["near_kitchen_left"][1] == pytest.approx(court.NET_Y_M - 2.1336)   # 7 ft from the net
    assert pts["far_centre_kitchen"] == pytest.approx([0.0, court.NET_Y_M + 2.1336])


def test_hflip_permutation_is_the_court_mirror():
    perm = court.HFLIP_PERMUTATION
    assert [perm[perm[i]] for i in range(12)] == list(range(12))
    mirrored = court.COURT_POINTS * [-1, 1]
    assert np.allclose(mirrored, court.COURT_POINTS[perm])


def test_homography_fit_roundtrip_and_outlier():
    h_true = np.array([[60.0, -8.0, 400.0], [3.0, -25.0, 600.0], [0.0, -0.03, 1.0]])
    img = court.project(h_true, court.COURT_POINTS)
    h, inliers = court.fit_homography(court.COURT_POINTS, img)
    assert inliers.all() and np.allclose(court.project(h, court.COURT_POINTS), img, atol=1e-6)
    assert np.allclose(court.image_to_court(h, img), court.COURT_POINTS, atol=1e-6)
    noisy = img.copy()
    noisy[5] += [80, -60]  # one badly wrong landmark
    h2, inliers2 = court.fit_homography(court.COURT_POINTS, noisy, ransac_px=5.0)
    assert not inliers2[5] and inliers2.sum() == 11
    assert np.abs(court.project(h2, court.COURT_POINTS) - img).max() < 1e-4


def test_homography_refuses_degenerate_points():
    left_sideline = [0, 4, 6, 2]  # four landmarks on one line
    img = court.project(np.eye(3), court.COURT_POINTS)
    assert court.fit_homography(court.COURT_POINTS[left_sideline], img[left_sideline]) is None
    assert court.fit_homography(court.COURT_POINTS[:3], img[:3]) is None
    assert court.fit_homography(court.COURT_POINTS[[0, 4, 6, 2, 1]], img[[0, 4, 6, 2, 1]]) is None  # all but one collinear


# ---------- data contracts and split rules ----------

def test_label_contracts_reject_bad_rows():
    with pytest.raises(ValueError):
        datasets.CourtSample(item_id="a", image="x.jpg", keypoints=[(0, 0, 2)] * 11)
    with pytest.raises(ValueError):
        datasets.DetectionSample(item_id="a", image="x.jpg", boxes=[(10, 10, 5, 20)])
    with pytest.raises(ValueError):
        datasets.BallPoint(frame=0, vis="visible")
    with pytest.raises(ValueError):
        datasets.BallClip(item_id="a", clip_id="c", frames="f", fps=30, ball=[{"frame": 1, "vis": "out"}, {"frame": 1, "vis": "out"}])
    assert datasets.BallPoint(frame=0, vis="out").x is None
    # a shared-schema ShotEvent record is accepted as an event label as is
    ev = datasets.EventLabel.model_validate({"event_id": "e", "match_id": "m", "timestamp_ms": 5, "actor_track_id": "t1",
                                             "shot_class": "dink", "confidence": 1.0, "provenance": "human_label"})
    assert ev.shot_class == "dink" and ev.actor_track_id == "t1"


def test_split_rules():
    samples = [datasets.DetectionSample(item_id=i, image="x.jpg") for i in ("a", "b", "c", "d")]
    assignment = {"a": "train", "b": "val", "c": "test", "d": "gold"}
    assert [s.item_id for s in datasets.select_split(samples, assignment, "train", "train")] == ["a"]
    assert [s.item_id for s in datasets.select_split(samples, assignment, "gold", "gate")] == ["d"]
    with pytest.raises(PermissionError):
        datasets.select_split(samples, assignment, "gold", "report")   # gold only for the release gate
    with pytest.raises(PermissionError):
        datasets.select_split(samples, assignment, "gold", "train")
    with pytest.raises(PermissionError):
        datasets.select_split(samples, assignment, "test", "train")    # training never reads test
    with pytest.raises(ValueError, match="not in the split file"):
        datasets.select_split(samples, {"a": "train"}, "train", "train")
    excluded = {**assignment, "a": "excluded"}
    assert datasets.select_split(samples, excluded, "train", "train") == []


# ---------- imaging ----------

def test_heatmap_render_decode_is_subpixel_exact():
    rng = np.random.default_rng(0)
    for _ in range(100):
        hm = np.zeros((40, 60), np.float32)
        x, y, sigma = rng.uniform(4, 56), rng.uniform(4, 36), rng.uniform(1.0, 3.0)
        imaging.render_gaussian(hm, x, y, sigma)
        px, py, score = imaging.decode_peak(hm)
        assert abs(px - x) < 0.01 and abs(py - y) < 0.01 and 0.8 < score <= 1.0


def test_labels_follow_the_image_through_a_warp():
    ys, xs = np.mgrid[0:200, 0:300]
    x0, y0 = 120.3, 80.8
    blob = 114 + 141 * np.exp(-(((xs + 0.5) - x0) ** 2 + ((ys + 0.5) - y0) ** 2) / (2 * 4.0 ** 2))
    src = np.repeat(blob[..., None], 3, axis=2).astype(np.uint8)
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(60):
        aug, _ = imaging.random_affine(rng, (240, 160), scale=(0.7, 1.4), translate=0.1, hflip=0.5)
        m = aug @ imaging.resize_matrix((300, 200), (240, 160))
        ex, ey = imaging.warp_points(np.array([[x0, y0]]), m)[0]
        if not (25 < ex < 215 and 25 < ey < 135):
            continue
        out = imaging.warp_image(src, m, (240, 160)).astype(np.float64)[..., 0] - 114
        out[out < 3] = 0
        yy, xx = np.mgrid[0:160, 0:240]
        cx, cy = (out * (xx + 0.5)).sum() / out.sum(), (out * (yy + 0.5)).sum() / out.sum()
        assert abs(cx - ex) < 0.1 and abs(cy - ey) < 0.1
        checked += 1
    assert checked > 20


def test_warp_boxes_clips_and_drops():
    m = imaging.resize_matrix((300, 200), (150, 100))
    boxes, keep = imaging.warp_boxes(np.array([[10, 10, 50, 90], [290, 190, 400, 300], [100, 50, 101, 51]]), m, (150, 100))
    assert boxes[0].tolist() == [5, 5, 25, 45] and keep.tolist() == [True, False, False]
    empty, keep0 = imaging.warp_boxes(np.zeros((0, 4)), m, (150, 100))
    assert empty.shape == (0, 4) and keep0.shape == (0,)


def test_heatmap_loss_is_minimised_by_the_target():
    hm = np.zeros((1, 1, 24, 32), np.float32)
    imaging.render_gaussian(hm[0, 0], 10.3, 12.7, 2.0)
    target = torch.from_numpy(hm)
    best = torch.logit(target.clamp(1e-6, 1 - 1e-6))
    at_target = float(imaging.heatmap_loss(best, target))
    assert at_target < 1e-6
    assert float(imaging.heatmap_loss(torch.full_like(target, -6.0), target)) > 0.5      # missing the peak costs
    assert float(imaging.heatmap_loss(torch.roll(best, 1, 3), target)) > at_target + 1e-3  # one pixel off costs
    masked = imaging.heatmap_loss(torch.zeros(2, 3, 8, 8), torch.zeros(2, 3, 8, 8), torch.zeros(2, 3, 1, 1))
    assert float(masked) == 0.0


# ---------- class imbalance ----------

def test_class_weights():
    counts = [1000, 100, 10, 0]
    for scheme in ("inverse", "inv_sqrt", "effective"):
        w = imbalance.class_weights(counts, scheme, max_ratio=0)
        assert w[3] == 0 and w[0] < w[1] < w[2]
        assert np.dot(w, counts) == pytest.approx(sum(counts))      # mean weight over examples is 1
    assert imbalance.class_weights(counts, "inv_sqrt", max_ratio=0)[2] / imbalance.class_weights(counts, "inv_sqrt", max_ratio=0)[0] == pytest.approx(10.0)
    capped = imbalance.class_weights(counts, "inverse", max_ratio=20)
    assert capped[2] / capped[0] == pytest.approx(20.0)
    assert imbalance.class_weights(counts, "none").tolist() == [1, 1, 1, 0]
    with pytest.raises(ValueError):
        imbalance.class_weights([0, 0])
    with pytest.raises(ValueError):
        imbalance.class_weights([1, 2], "nope")


def test_sampling_weights_balance_classes():
    labels = [0] * 90 + [1] * 10
    w = imbalance.sample_weights(labels, 2, power=1.0)
    assert w[:90].sum() == pytest.approx(w[90:].sum())               # fully balanced
    w_half = imbalance.sample_weights(labels, 2, power=0.5)
    assert w_half[90:].sum() / w_half[:90].sum() == pytest.approx(1 / 3)  # sqrt(10/90)
    sampler = imbalance.balanced_sampler(labels, 2, power=1.0, seed=0)
    drawn = np.array(labels)[list(sampler)]
    assert 0.3 < drawn.mean() < 0.7


def test_weighted_focal_loss_matches_cross_entropy():
    g = torch.Generator().manual_seed(0)
    logits, target = torch.randn(32, 5, generator=g), torch.randint(0, 5, (32,), generator=g)
    weight = torch.tensor([1.0, 2.0, 0.5, 3.0, 1.0])
    assert float(imbalance.weighted_focal_loss(logits, target)) == pytest.approx(float(F.cross_entropy(logits, target)), rel=1e-5)
    assert float(imbalance.weighted_focal_loss(logits, target, weight)) == pytest.approx(float(F.cross_entropy(logits, target, weight=weight)), rel=1e-5)
    assert float(imbalance.weighted_focal_loss(logits, target, weight, gamma=2.0)) < float(imbalance.weighted_focal_loss(logits, target, weight))


def test_calibration_fixes_overconfidence_and_prior_shift():
    rng = np.random.default_rng(0)
    n, k = 4000, 4
    priors = np.array([0.7, 0.2, 0.07, 0.03])
    y = rng.choice(k, size=n, p=priors)
    clean = rng.normal(0, 1.0, size=(n, k))
    clean[np.arange(n), y] += 2.0
    # a model trained with balanced classes: too sharp, and blind to the real class mix
    logits = 3.0 * clean
    raw = imbalance.Calibrator()
    temp = imbalance.fit_calibrator(logits, y, "temperature")
    vec = imbalance.fit_calibrator(logits, y, "vector", l2=0.0)
    nll = lambda c: imbalance.nll(c.probabilities(logits), y)  # noqa: E731
    assert nll(vec) < nll(temp) < nll(raw)
    assert temp.temperature == pytest.approx(1.5, abs=0.1)            # the exact answer for this construction is 1.5
    assert vec.bias[0] > vec.bias[3]                                  # common class gets its prior back
    conf = lambda c: c.probabilities(logits).max(axis=1)  # noqa: E731
    ok = lambda c: c.probabilities(logits).argmax(axis=1) == y  # noqa: E731
    ece = lambda c: metrics.expected_calibration_error(conf(c).tolist(), ok(c).tolist())  # noqa: E731
    assert ece(vec) < 0.03 < ece(raw)
    again = imbalance.Calibrator.from_dict(json.loads(json.dumps(vec.to_dict())))
    assert np.allclose(again.probabilities(logits), vec.probabilities(logits))
    assert imbalance.fit_calibrator(logits, y, "none").to_dict() == {"temperature": 1.0, "bias": None}


def test_risk_coverage():
    rows = imbalance.risk_coverage([0.9, 0.8, 0.4, 0.3], [True, True, False, True], [0.5, 0.95])
    assert rows[0] == {"threshold": 0.5, "coverage": 0.5, "accuracy": 1.0}
    assert rows[1]["coverage"] == 0.0 and rows[1]["accuracy"] is None


# ---------- config and run records ----------

def test_config_overrides_and_validation():
    cfg = runlog.load_config("shot_classification", overrides=["train.lr=1e-4", "train.epochs=3", "model.type=lgbm", "new.section.x=[1, 2]"])
    assert cfg["train"]["lr"] == pytest.approx(1e-4) and isinstance(cfg["train"]["lr"], float)
    assert cfg["train"]["epochs"] == 3 and cfg["model"]["type"] == "lgbm" and cfg["new"]["section"]["x"] == [1, 2]
    assert runlog.load_config("shot_classification")["train"]["lr"] == pytest.approx(0.002)   # the file itself is untouched
    with pytest.raises(ValueError):
        runlog.load_config("shot_classification", CONFIGS / "ball_tracking.yaml")
    with pytest.raises(ValueError, match="unknown key"):
        runlog.section({"model": {"typo": 1}}, "model", {"type": "auto"})
    assert runlog.section({}, "model", {"type": "auto"}) == {"type": "auto"}
    assert runlog.config_hash({"a": 1, "b": 2}) == runlog.config_hash({"b": 2, "a": 1}) != runlog.config_hash({"a": 1, "b": 3})
    assert runlog.numeric_leaves({"a": {"b": 1.5, "c": "x", "d": None, "e": True}, "f": 2}) == {"a.b": 1.5, "f": 2.0}


def test_every_config_section_is_understood_by_its_component():
    """A typo in a YAML key must fail loudly, so check each shipped config parses with its own defaults."""
    from pbml.components import (ball_tracking, contact_spotting, court_calibration, player_detection, player_tracking,
                                 rally_segmentation, shot_classification)

    sections = {
        "court_calibration": (court_calibration, {"model": "MODEL_DEFAULTS", "augment": "AUGMENT_DEFAULTS", "eval": "EVAL_DEFAULTS"}),
        "player_detection": (player_detection, {"model": "MODEL_DEFAULTS", "augment": "AUGMENT_DEFAULTS", "eval": "EVAL_DEFAULTS"}),
        "player_tracking": (player_tracking, {"tracker": "TRACKER_DEFAULTS", "detector": "DETECTOR_DEFAULTS", "eval": "EVAL_DEFAULTS"}),
        "ball_tracking": (ball_tracking, {"model": "MODEL_DEFAULTS", "augment": "AUGMENT_DEFAULTS", "eval": "EVAL_DEFAULTS"}),
        "rally_segmentation": (rally_segmentation, {"model": "MODEL_DEFAULTS", "decode": "DECODE_DEFAULTS"}),
        "contact_spotting": (contact_spotting, {"model": "MODEL_DEFAULTS", "decode": "DECODE_DEFAULTS"}),
        "shot_classification": (shot_classification, {"model": "MODEL_DEFAULTS", "imbalance": "IMBALANCE_DEFAULTS"}),
    }
    assert set(sections) == set(COMPONENTS)
    for name, (module, names) in sections.items():
        cfg = runlog.load_config(name)
        for key, defaults in names.items():
            assert key in cfg, f"{name}.yaml should spell out its {key!r} section"
            runlog.section(cfg, key, getattr(module, defaults))
        if "train" in cfg:
            engine.TrainSettings.from_dict(runlog.section(cfg, "train", {**engine.TRAIN_DEFAULTS, **module.TRAIN_OVERRIDES}))
        assert set(cfg.get("sweep", {})) <= set(getattr(module, "TRACKER_DEFAULTS", {}))


def test_train_settings_types():
    s = engine.TrainSettings.from_dict({"lr": "0.001", "epochs": 3.0, "amp": False})
    assert s.lr == 0.001 and s.epochs == 3 and isinstance(s.epochs, int) and s.amp is False
    for bad in ({"epochs": 2.5}, {"amp": 1}, {"lr": True}, {"mode": "up"}, {"nope": 1}, {"epochs": 0}, {"ema_decay": 1.0}, {"lr": None}):
        with pytest.raises(ValueError):
            engine.TrainSettings.from_dict(bad)


# ---------- the training loop ----------

class _Line(torch.utils.data.Dataset):
    def __init__(self, n: int = 64):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 3, generator=g)
        self.y = self.x @ torch.tensor([1.0, -2.0, 0.5]) + 0.3

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]


def _fit(tmp_path: Path, epochs: int, resume: bool = False, **kw):
    engine.seed_everything(0)
    data = _Line()
    loader = engine.make_loader(data, 16, shuffle=True, workers=0, seed=0)
    model = torch.nn.Linear(3, 1)
    settings = engine.TrainSettings.from_dict({"epochs": epochs, "lr": 0.3, "warmup_steps": 2, "weight_decay": 0.0, "workers": 0, **kw})
    trainer = engine.Trainer(model, settings, tmp_path, torch.device("cpu"))

    def step(m, batch, device):
        x, y = batch
        return F.mse_loss(m(x)[:, 0], y), {}

    def validate(m):
        return {"loss": float(F.mse_loss(m(data.x)[:, 0], data.y))}

    return trainer, trainer.fit(loader, step, validate, meta={"note": "line"}, resume=resume)


def test_trainer_learns_saves_and_resumes(tmp_path: Path):
    trainer, result = _fit(tmp_path, epochs=30, ema_decay=0.0, patience=0)
    assert result["best"] < 0.05 and trainer.epoch == 30
    ckpt = engine.load_checkpoint(tmp_path / "best.pt")        # loads with weights_only=True
    assert ckpt["meta"]["note"] == "line" and ckpt["meta"]["epoch"] == result["epoch"]
    assert engine.update_checkpoint_meta(tmp_path / "best.pt", {"threshold": 0.4})["threshold"] == 0.4
    assert engine.load_checkpoint(tmp_path / "best.pt")["meta"]["note"] == "line"
    # an interrupted run: 6 of 20 epochs, then continue to the end from last.pt
    run2 = tmp_path / "interrupted"
    first, _ = _fit(run2, epochs=20, ema_decay=0.0, patience=0)
    state = torch.load(run2 / "last.pt", weights_only=True)
    assert state["epoch"] == 20
    state["epoch"], state["global_step"] = 6, 24
    torch.save(state, run2 / "last.pt")
    resumed, _ = _fit(run2, epochs=20, resume=True, ema_decay=0.0, patience=0)
    assert resumed.epoch == 20 and resumed.global_step == 24 + 14 * 4
    with pytest.raises(FileNotFoundError):
        _fit(tmp_path / "nothing", epochs=2, resume=True)


def test_trainer_ema_early_stop_and_nan_guard(tmp_path: Path):
    trainer, result = _fit(tmp_path / "ema", epochs=30, ema_decay=0.9, patience=0)
    assert result["best"] < 0.05                                 # the averaged weights are the ones evaluated
    stopped, _ = _fit(tmp_path / "stop", epochs=300, ema_decay=0.0, patience=3, lr=1.0)
    assert stopped.epoch < 300
    engine.seed_everything(0)
    model = torch.nn.Linear(3, 1)
    bad = engine.Trainer(model, engine.TrainSettings.from_dict({"epochs": 1, "workers": 0}), tmp_path / "nan", torch.device("cpu"))
    loader = engine.make_loader(_Line(), 16, shuffle=False, workers=0, seed=0)
    with pytest.raises(FloatingPointError, match="loss became"):
        bad.fit(loader, lambda m, b, d: (m(b[0]).sum() * float("nan"), {}), lambda m: {"loss": 0.0})
    with pytest.raises(KeyError, match="monitor"):
        _fit(tmp_path / "monitor", epochs=1, monitor="not_reported")


def test_decay_groups_split_backbone_and_biases():
    model = torch.nn.ModuleDict({"backbone": torch.nn.Linear(4, 4), "head": torch.nn.Linear(4, 2)})
    groups = engine.split_decay_groups(model, lr=1.0, weight_decay=0.1, backbone_lr_mult=0.1, backbone_prefixes=("backbone.",))
    seen = {(round(g["lr"], 3), g["weight_decay"]): sum(p.numel() for p in g["params"]) for g in groups}
    assert seen == {(0.1, 0.1): 16, (0.1, 0.0): 4, (1.0, 0.1): 8, (1.0, 0.0): 2}


# ---------- metrics added for training ----------

def test_average_precision_hand_worked():
    gt = {0: [(0, 0, 10, 10), (50, 50, 60, 60)], 1: [(0, 0, 10, 10)]}
    pred = {0: [((1, 1, 10, 10), 0.9), ((100, 100, 110, 110), 0.8), ((50, 50, 60, 60), 0.3)], 1: [((0, 0, 10, 10), 0.7)]}
    # ranked: hit, miss, hit, hit -> precision envelope 1, .75, .75, .75 at recall 1/3, 1/3, 2/3, 1
    assert metrics.average_precision(gt, pred) == round(1 / 3 + 0.75 / 3 + 0.75 / 3, 4)
    assert metrics.average_precision(gt, {}) == 0.0 and metrics.average_precision({}, pred) == 0.0


def test_event_pairs_pooling_and_plateau():
    assert metrics.match_event_pairs([1000, 2000, 3000], [1050, 1100, 2900, 5000], 200) == [(0, 0), (2, 2)]
    pooled = metrics.pool_event_scores([metrics.match_events([1000], [1050], 200), metrics.match_events([1000, 2000], [1900], 200)])
    assert (pooled["tp"], pooled["fp"], pooled["fn"], pooled["mean_abs_error_ms"]) == (2, 0, 1, 75.0)
    assert metrics.pool_event_scores([metrics.match_events([], [], 200)])["mean_abs_error_ms"] is None
    assert metrics.plateau_argmax([0.1, 0.9, 0.9, 0.9, 0.2]) == 2
    assert metrics.plateau_argmax([1, 0, 1, 1, 1, 1, 0]) == 3 and metrics.plateau_argmax([0.5]) == 0


# ---------- match features ----------

def _features(t: int = 50) -> features.MatchFeatures:
    rng = np.random.default_rng(0)
    xy = rng.uniform([-3, 0], [3, 13], size=(t, 4, 2)).astype(np.float32)
    box = np.sort(rng.uniform(0, 1, size=(t, 4, 2, 2)), axis=2).transpose(0, 1, 3, 2).reshape(t, 4, 4)[:, :, [0, 2, 1, 3]]
    ball = rng.uniform(0, 1, size=(t, 2)).astype(np.float32)
    ball[10:14] = np.nan
    xy[20:25, 2] = np.nan
    return features.MatchFeatures(30.0, np.arange(t) * 33, xy, box, ball, np.isfinite(ball[:, 0]).astype(np.float32),
                                  track_slots={"a": 0, "b": 1, "c": 2, "d": 3})


def test_features_roundtrip_and_validation(tmp_path: Path):
    mf = _features()
    mf.save(tmp_path / "f.npz")
    back = features.MatchFeatures.load(tmp_path / "f.npz")
    assert back.track_slots == mf.track_slots and back.fps == 30.0 and back.pose is None
    assert np.array_equal(back.players_xy, mf.players_xy, equal_nan=True) and np.array_equal(back.ball_xy, mf.ball_xy, equal_nan=True)
    assert mf.frame_at(33 * 4.5) == pytest.approx(4.5) and mf.time_at(4.5) == pytest.approx(33 * 4.5)
    half = mf.decimate(15.0)
    assert len(half) == 25 and half.fps == 15.0 and half.t_ms[1] == 66
    assert mf.decimate(60.0) is mf                                   # never upsamples
    with pytest.raises(ValueError):
        features.MatchFeatures(30.0, np.arange(5), np.zeros((5, 3, 2)), np.zeros((5, 4, 4)), np.zeros((5, 2)), np.zeros(5))
    with pytest.raises(ValueError):
        features.MatchFeatures(30.0, np.array([0, 5, 5]), np.zeros((3, 4, 2)), np.zeros((3, 4, 4)), np.zeros((3, 2)), np.zeros(3))


def test_velocity_handles_gaps():
    x = np.array([0.0, 1.0, 2.0, np.nan, 4.0, 5.0], dtype=np.float32)[:, None]
    v = features.velocity(x, dt=0.5)[:, 0]
    assert v.tolist() == [2.0, 2.0, 2.0, 0.0, 2.0, 2.0]             # one-sided next to the gap, 0 inside it
    assert features.velocity(np.zeros((1, 2), np.float32), 1.0).tolist() == [[0.0, 0.0]]


def test_timeline_features_and_slot_permutation():
    mf = _features()
    x = features.timeline_features(mf)
    assert x.shape == (50, features.TIMELINE_DIM) and np.isfinite(x).all()
    present_col = 2 * features.PLAYER_BLOCK + 4
    assert x[20:25, present_col].tolist() == [0.0] * 5 and x[0, present_col] == 1.0
    ball_present = features.SLOTS * features.PLAYER_BLOCK + 6
    assert x[10:14, ball_present].tolist() == [0.0] * 4
    for perm in features.SLOT_PERMUTATIONS:
        inverse = [perm.index(k) for k in range(4)]
        assert np.array_equal(features.permute_slots(features.permute_slots(x, perm), inverse), x)
    swapped = features.permute_slots(x, [1, 0, 2, 3])
    assert np.array_equal(swapped[:, :5], x[:, 5:10]) and np.array_equal(swapped[:, 10:20], x[:, 10:20])


def test_build_features_and_slot_assignment():
    def track(tid, pts, **kw):
        return {"track_id": tid, "points": [{"t_ms": t, "bbox_xyxy": [x, 100, x + 50, 300], "court_xy_m": [cx, cy]} for t, x, cx, cy in pts], **kw}

    # identities known: slots follow team and player
    named = [track("t1", [(0, 100, -1, 2)], team="us", player_id="b"), track("t2", [(0, 300, 1, 2)], team="us", player_id="a"),
             track("t3", [(0, 500, -1, 11)], team="them", player_id="x"), track("t4", [(100, 520, -1, 11)], team="them", player_id="x")]
    assert features.assign_slots(named) == {"t1": 1, "t2": 0, "t3": 2, "t4": 2}
    # identities unknown: split by side of the net, fragments of one player share a slot
    anon = [track("n1", [(0, 100, -2, 2), (100, 110, -2, 2)]), track("n2", [(0, 300, 2, 3), (300, 300, 2, 3)]),
            track("f1", [(0, 500, 0, 11), (300, 500, 0, 11)]), track("n3", [(200, 115, -2.1, 2.2), (300, 120, -2, 2)])]
    slots = features.assign_slots(anon)
    assert slots["n1"] == slots["n3"] != slots["n2"] and slots["f1"] in (2, 3) and {slots["n1"], slots["n2"]} == {0, 1}
    mf = features.build_features(anon, [{"t_ms": 100, "x": 640, "y": 360, "confidence": 0.9}], fps=10.0, n_frames=4, frame_wh=(1280, 720))
    assert mf.t_ms.tolist() == [0, 100, 200, 300]
    assert mf.ball_xy[1].tolist() == [0.5, 0.5] and np.isnan(mf.ball_xy[0]).all() and mf.ball_conf.tolist() == pytest.approx([0, 0.9, 0, 0])
    s = slots["n1"]
    assert mf.players_xy[0, s].tolist() == [-2, 2] and mf.players_xy[2, s].tolist() == pytest.approx([-2.1, 2.2])
    assert mf.players_box[0, s].tolist() == pytest.approx([100 / 1280, 100 / 720, 150 / 1280, 300 / 720])
    assert np.isnan(mf.players_xy[1, slots["n2"]]).all()             # no detection of that player on that frame
