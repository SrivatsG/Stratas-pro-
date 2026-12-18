"""Shot classification: the class of each contact (serve, return, dink, ...) or "unknown".

Input      a short window of match features around the contact, re-expressed from the hitter's
           point of view (hitter always on the near side; partner and opponents in fixed
           order), plus context such as the shot's position in the rally.
Models     lgbm      gradient-boosted trees on summary statistics of the window (strong on
                     small datasets, handles missing values natively)
           temporal  a small 1-D convolutional network on the raw window
           auto      train both, keep the one with the better validation macro-F1
Imbalance  class weights (inverse square-root frequency by default) and optionally focal loss
           or balanced sampling; classes with too few training examples are folded into
           "unknown" instead of being guessed. Afterwards a calibrator is fitted on the
           validation split (natural class mix), so the reported confidence is honest.
Abstain    "unknown" is a trained class; in addition any prediction whose calibrated confidence
           is below `abstain_threshold` is reported as unknown.
Metrics    macro-F1 over the real classes (with a bootstrap interval over matches), per-class
           precision / recall / F1, unknown rate, calibration error (ECE), risk-coverage table.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import features as F_
from .. import metrics
from ..court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M
from ..datasets import SequenceItem, load_split
from ..engine import (TRAIN_DEFAULTS, Trainer, TrainSettings, load_checkpoint, make_loader, seed_everything,
                      update_checkpoint_meta)
from ..imbalance import (Calibrator, balanced_sampler, class_counts, class_weights, fit_calibrator, risk_coverage,
                         weighted_focal_loss)
from ..runlog import section, write_json
from . import RunContext

UNKNOWN = metrics.UNKNOWN
DEFAULT_CLASSES = ["serve", "return", "dink", "drive", "drop", "volley", "lob", "overhead", "reset", UNKNOWN]

MODEL_DEFAULTS = {
    "type": "auto", "fps": 30.0, "before_ms": 700, "after_ms": 500, "use_pose": True,
    "hidden": 96, "dropout": 0.2,                                              # temporal
    "n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 5,   # lgbm
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "early_stopping_rounds": 100,
}
IMBALANCE_DEFAULTS = {"loss_weights": "inv_sqrt", "max_ratio": 20.0, "sampler_power": 0.0, "focal_gamma": 0.0,
                      "label_smoothing": 0.05, "min_train_count": 20, "calibration": "vector"}
TRAIN_OVERRIDES = {"epochs": 80, "batch_size": 64, "lr": 2e-3, "warmup_steps": 50, "monitor": "macro_f1_raw", "mode": "max",
                   "patience": 15, "amp": False, "workers": 0, "ema_decay": 0.99}
DEFAULT_ABSTAIN = 0.6

BASE_CHANNELS = 17   # see window(): positions, ball, time
POSE_CHANNELS = 2 * F_.POSE_JOINTS
CONTEXT_DIM = 12


# ---------- features ----------

def _partner(slot: int) -> int:
    return slot ^ 1


def _opponents(slot: int) -> tuple[int, int]:
    return (2, 3) if slot < 2 else (0, 1)


def window_steps(model_cfg: dict) -> tuple[int, int]:
    """Samples before and after the contact, at the model frame rate."""
    fps = float(model_cfg["fps"])
    return int(round(model_cfg["before_ms"] / 1000 * fps)), int(round(model_cfg["after_ms"] / 1000 * fps))


def window(mf: F_.MatchFeatures, t_ms: float, slot: int, model_cfg: dict, shot_index: int | None,
           prev_gap_s: float | None, next_gap_s: float | None) -> tuple[np.ndarray, np.ndarray]:
    """One shot -> (sequence (L, C) with NaN for missing values, context (CONTEXT_DIM,)).

    The window is sampled at the model frame rate whatever the video's own rate is, so every
    shot has the same length. Court coordinates are rotated so the hitter is always on the
    near side, which makes a near-side and a far-side dink look the same.
    """
    dt = 1.0 / float(model_cfg["fps"])
    nb, na = window_steps(model_cfg)
    times = t_ms + np.arange(-nb, na + 1) * 1000.0 * dt
    idx = np.rint(np.interp(times, mf.t_ms, np.arange(len(mf)))).astype(np.int64)
    inside = (times >= mf.t_ms[0] - 500.0 * dt) & (times <= mf.t_ms[-1] + 500.0 * dt)
    safe = np.clip(idx, 0, len(mf) - 1)

    def take(a: np.ndarray) -> np.ndarray:
        out = a[safe].astype(np.float32).copy()
        out[~inside] = np.nan
        return out

    xy, box, ball = take(mf.players_xy), take(mf.players_box), take(mf.ball_xy)
    hit_y = xy[nb, slot, 1]
    if not np.isfinite(hit_y):
        ys = xy[:, slot, 1]
        hit_y = np.nanmedian(ys) if np.isfinite(ys).any() else np.nan
    far = bool(np.isfinite(hit_y) and hit_y > NET_Y_M)
    sign = -1.0 if far else 1.0
    if far:
        xy = np.stack([-xy[..., 0], COURT_LENGTH_M - xy[..., 1]], axis=-1)
    norm = np.stack([xy[..., 0] / (COURT_WIDTH_M / 2), (xy[..., 1] - NET_Y_M) / NET_Y_M], axis=-1)  # (L, 4, 2)
    opp = list(_opponents(slot))
    opp_x = [norm[nb, o, 0] if np.isfinite(norm[nb, o, 0]) else np.inf for o in opp]
    opp = [o for _, o in sorted(zip(opp_x, opp))]
    hitter = norm[:, slot]
    hvel = F_.velocity(xy[:, slot], dt) / 5.0
    hvel[~np.isfinite(xy[:, slot])] = np.nan
    hbox = box[:, slot]
    height = np.maximum(hbox[:, 3] - hbox[:, 1], 1e-3)
    rel = np.stack([sign * (ball[:, 0] - (hbox[:, 0] + hbox[:, 2]) / 2) / height, (ball[:, 1] - hbox[:, 3]) / height], axis=-1)
    rel = np.clip(rel, -8, 8)
    bvel = F_.velocity(ball, dt) * sign / 2.0
    bvel[~np.isfinite(ball)] = np.nan
    speed = np.linalg.norm(bvel, axis=1, keepdims=True)
    ball_ok = np.isfinite(ball).all(axis=1, keepdims=True).astype(np.float32)
    offset = (np.arange(-nb, na + 1, dtype=np.float32) / max(nb, 1))[:, None]
    cols = [hitter, hvel, norm[:, _partner(slot)], norm[:, opp[0]], norm[:, opp[1]], rel, bvel, speed, ball_ok, offset]
    if model_cfg["use_pose"]:
        pose = take(mf.pose)[:, slot].reshape(len(idx), -1) if mf.pose is not None else np.full((len(idx), POSE_CHANNELS), np.nan, np.float32)
        cols.append(pose)
    seq = np.concatenate(cols, axis=1).astype(np.float32)

    ctx = np.zeros(CONTEXT_DIM, dtype=np.float32)
    ctx[0] = float(far)
    if np.isfinite(hitter[nb]).all():
        ctx[1], ctx[2], ctx[3] = -hitter[nb, 1], abs(hitter[nb, 0]), 1.0   # distance from the net (0 at net, 1 at baseline), |x|
    if shot_index is not None:
        ctx[4], ctx[5], ctx[6] = shot_index == 1, shot_index == 2, shot_index == 3
        ctx[7], ctx[8] = min(np.log(shot_index) / 3.0, 1.0), 1.0
    if prev_gap_s is not None:
        ctx[9] = min(prev_gap_s, 3.0) / 3.0
    if next_gap_s is not None:
        ctx[10] = min(next_gap_s, 3.0) / 3.0
    ctx[11] = float(prev_gap_s is not None) + 2.0 * float(next_gap_s is not None)
    return seq, ctx


def seq_channels(model_cfg: dict) -> int:
    return BASE_CHANNELS + (POSE_CHANNELS if model_cfg["use_pose"] else 0)


def summary_features(seq: np.ndarray, ctx: np.ndarray, nb: int) -> np.ndarray:
    """Window -> flat vector for the tree model: per channel, the value at contact and statistics
    before / after it. Missing values stay NaN (LightGBM handles them)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pre, post = seq[:nb + 1], seq[nb:]
        stats = [seq[nb], np.nanmean(pre, axis=0), np.nanmean(post, axis=0), np.nanmin(seq, axis=0), np.nanmax(seq, axis=0),
                 np.nanstd(seq, axis=0), np.nanmean(post, axis=0) - np.nanmean(pre, axis=0)]
    return np.concatenate([*stats, ctx]).astype(np.float32)


def net_input(seq: np.ndarray) -> np.ndarray:
    """Window -> network input: NaN replaced by 0 plus one "was present" flag per value group."""
    flags = np.stack([np.isfinite(seq[:, 0]), np.isfinite(seq[:, 4]), np.isfinite(seq[:, 6]), np.isfinite(seq[:, 8]),
                      np.isfinite(seq[:, 10]), np.isfinite(seq[:, -1])], axis=1).astype(np.float32)
    return np.concatenate([np.nan_to_num(seq, nan=0.0), flags], axis=1)


NET_FLAGS = 6


class ShotSet:
    """All labelled shots of a split as arrays."""

    def __init__(self, seqs: list[np.ndarray], ctxs: list[np.ndarray], labels: list[str], groups: list[str], nb: int):
        self.seq = np.stack(seqs) if seqs else np.zeros((0, 1, 1), np.float32)
        self.ctx = np.stack(ctxs) if ctxs else np.zeros((0, CONTEXT_DIM), np.float32)
        self.labels, self.groups, self.nb = list(labels), list(groups), nb

    def __len__(self) -> int:
        return len(self.labels)

    def tabular(self) -> np.ndarray:
        return np.stack([summary_features(s, c, self.nb) for s, c in zip(self.seq, self.ctx)])


def shot_indices(events: list) -> list[int | None]:
    """Position of each event in its rally: the label's own shot_index, else its order within rally_id."""
    by_rally: dict[str, list[int]] = {}
    for i, e in enumerate(events):
        if e.rally_id is not None:
            by_rally.setdefault(e.rally_id, []).append(i)
    order: dict[int, int] = {}
    for idxs in by_rally.values():
        for rank, i in enumerate(sorted(idxs, key=lambda i: events[i].timestamp_ms), 1):
            order[i] = rank
    return [e.shot_index if e.shot_index is not None else order.get(i) for i, e in enumerate(events)]


def build_shots(root: Path, items: list[SequenceItem], model_cfg: dict, classes: list[str]) -> tuple[ShotSet, dict]:
    seqs, ctxs, labels, groups = [], [], [], []
    skipped = {"no_class": 0, "no_hitter": 0}
    nb = window_steps(model_cfg)[0]
    for item in items:
        mf = F_.MatchFeatures.load(Path(root) / item.features)
        events = sorted(item.events or [], key=lambda e: e.timestamp_ms)
        index = shot_indices(events)
        for i, e in enumerate(events):
            if e.shot_class is None:
                skipped["no_class"] += 1
                continue
            if e.shot_class not in classes:
                raise ValueError(f"item {item.item_id}: shot_class {e.shot_class!r} is not in the configured classes {classes}")
            slot = None if e.actor_track_id is None else mf.track_slots.get(str(e.actor_track_id))
            if slot is None:
                skipped["no_hitter"] += 1
                continue
            prev_gap = (e.timestamp_ms - events[i - 1].timestamp_ms) / 1000 if i > 0 else None
            next_gap = (events[i + 1].timestamp_ms - e.timestamp_ms) / 1000 if i + 1 < len(events) else None
            seq, ctx = window(mf, e.timestamp_ms, slot, model_cfg, index[i], prev_gap, next_gap)
            seqs.append(seq); ctxs.append(ctx); labels.append(e.shot_class); groups.append(item.item_id)
    return ShotSet(seqs, ctxs, labels, groups, nb), skipped


# ---------- scoring ----------

def predict_names(prob: np.ndarray, classes: list[str], abstain: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Calibrated probabilities -> (reported class names, confidence, raw argmax index)."""
    arg = prob.argmax(axis=1)
    conf = prob.max(axis=1)
    names = [UNKNOWN if (classes[a] == UNKNOWN or c < abstain) else classes[a] for a, c in zip(arg, conf)]
    return names, conf, arg


def macro_f1_fast(true_idx: np.ndarray, pred_idx: np.ndarray, real: list[int]) -> float:
    """Same definition as metrics.classification_report()['macro_f1'], vectorised for the bootstrap."""
    scores = []
    for c in real:
        t, p = true_idx == c, pred_idx == c
        support = int(t.sum())
        if support == 0:
            continue
        tp = int((t & p).sum())
        fp, fn = int(p.sum()) - tp, support - tp
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def bootstrap_interval(true_idx: np.ndarray, pred_idx: np.ndarray, groups: list[str], real: list[int], n: int = 500,
                       seed: int = 0) -> list[float] | None:
    """95% interval of macro-F1 from resampling whole matches (shots within a match are not independent)."""
    names = sorted(set(groups))
    if len(names) < 2:
        return None
    rng = np.random.default_rng(seed)
    rows = {g: np.flatnonzero(np.array(groups) == g) for g in names}
    vals = []
    for _ in range(n):
        pick = np.concatenate([rows[names[k]] for k in rng.integers(0, len(names), len(names))])
        vals.append(macro_f1_fast(true_idx[pick], pred_idx[pick], real))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def score(prob: np.ndarray, shots: ShotSet, classes: list[str], abstain: float) -> dict:
    """Full report for calibrated probabilities (N, len(classes))."""
    real_names = [c for c in classes if c != UNKNOWN]
    names, conf, arg = predict_names(prob, classes, abstain)
    report = metrics.classification_report(shots.labels, names, labels=real_names)
    true_idx = np.array([classes.index(c) for c in shots.labels], dtype=np.int64)
    pred_idx = np.array([classes.index(c) for c in names], dtype=np.int64)
    real = [classes.index(c) for c in real_names]
    correct = arg == true_idx
    report.update({
        "macro_f1_ci95": bootstrap_interval(true_idx, pred_idx, shots.groups, real),
        "macro_f1_raw": round(macro_f1_fast(true_idx, arg, real), 4),  # argmax only, no abstaining
        "ece": metrics.expected_calibration_error(conf.tolist(), correct.tolist()),
        "abstain_threshold": abstain,
        "selective": metrics.selective_accuracy(shots.labels, [classes[a] for a in arg], conf.tolist(), abstain),
        "risk_coverage": risk_coverage(conf, correct, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
        "n_matches": len(set(shots.groups)),
        "low_support_classes": [c for c in real_names if 0 < report["per_class"][c]["support"] < 20],
    })
    return report


def demote_rare(train_labels: list[str], classes: list[str], min_count: int) -> list[str]:
    """Real classes with fewer than `min_count` training examples; they are trained as unknown."""
    counts = {c: train_labels.count(c) for c in classes}
    return [c for c in classes if c != UNKNOWN and counts[c] < min_count]


def _relabel(labels: list[str], demoted: list[str]) -> list[str]:
    return [UNKNOWN if c in demoted else c for c in labels]


# ---------- temporal model ----------

class ShotNet(nn.Module):
    def __init__(self, channels: int, n_classes: int, hidden: int = 96, dropout: float = 0.2):
        super().__init__()
        def conv(cin: int, cout: int, dilation: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv1d(cin, cout, 5, padding=2 * dilation, dilation=dilation), nn.BatchNorm1d(cout), nn.ReLU(inplace=True))
        self.convs = nn.Sequential(conv(channels, hidden, 1), conv(hidden, hidden, 2), conv(hidden, hidden, 4))
        self.ctx = nn.Sequential(nn.Linear(CONTEXT_DIM, 32), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * hidden + 32, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, seq: torch.Tensor, ctx: torch.Tensor, centre: int) -> torch.Tensor:
        y = self.convs(seq.transpose(1, 2))
        pooled = torch.cat([y.mean(dim=2), y.amax(dim=2), y[:, :, centre], self.ctx(ctx)], dim=1)
        return self.head(pooled)


class _ShotTensors(torch.utils.data.Dataset):
    def __init__(self, shots: ShotSet, y: np.ndarray, augment: bool):
        self.x = np.stack([net_input(s) for s in shots.seq]).astype(np.float32)
        self.ctx, self.y, self.augment = shots.ctx.astype(np.float32), y.astype(np.int64), augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict:
        x = self.x[i]
        if self.augment:
            rng = np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))
            x = x + rng.normal(0, 0.02, size=x.shape).astype(np.float32) * (x != 0)
            x[:, -NET_FLAGS:] = self.x[i][:, -NET_FLAGS:]
        return {"x": torch.from_numpy(x), "ctx": torch.from_numpy(self.ctx[i]), "y": torch.tensor(self.y[i])}


@torch.no_grad()
def _net_logits(model: ShotNet, shots: ShotSet, device: torch.device) -> np.ndarray:
    if len(shots) == 0:
        return np.zeros((0, model.head[-1].out_features), np.float32)
    x = torch.from_numpy(np.stack([net_input(s) for s in shots.seq]).astype(np.float32))
    ctx = torch.from_numpy(shots.ctx.astype(np.float32))
    out = [model(x[i:i + 512].to(device), ctx[i:i + 512].to(device), shots.nb).float().cpu().numpy() for i in range(0, len(x), 512)]
    return np.concatenate(out)


def _train_temporal(ctx: RunContext, settings: TrainSettings, model_cfg: dict, imb: dict, classes: list[str], abstain: float,
                    train_set: ShotSet, val_set: ShotSet, y_train: np.ndarray, y_val: np.ndarray, weights: np.ndarray,
                    meta: dict) -> tuple[Path, dict]:
    k = len(classes)
    model = ShotNet(seq_channels(model_cfg) + NET_FLAGS, k, int(model_cfg["hidden"]), float(model_cfg["dropout"]))
    sampler = balanced_sampler(y_train.tolist(), k, imb["sampler_power"], settings.seed) if imb["sampler_power"] > 0 else None
    loader = make_loader(_ShotTensors(train_set, y_train, True), min(settings.batch_size, len(train_set)), shuffle=True,
                         workers=settings.workers, seed=settings.seed, sampler=sampler, drop_last=len(train_set) > settings.batch_size)
    w = torch.as_tensor(weights, dtype=torch.float32)
    real = [i for i, c in enumerate(classes) if c != UNKNOWN]

    def step(m: nn.Module, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
        logits = m(batch["x"].to(device), batch["ctx"].to(device), train_set.nb)
        return weighted_focal_loss(logits, batch["y"].to(device), w, imb["focal_gamma"], imb["label_smoothing"]), {}

    def validate(m: nn.Module) -> dict:
        logits = _net_logits(m, val_set, ctx.device)
        return {"macro_f1_raw": round(macro_f1_fast(y_val, logits.argmax(axis=1), real), 4),
                "accuracy_raw": round(float((logits.argmax(axis=1) == y_val).mean()), 4)}

    trainer = Trainer(model, settings, Path(ctx.out_dir) / "temporal", ctx.device, ctx.logger)
    result = trainer.fit(loader, step, validate, meta={**meta, "model_type": "temporal"}, resume=ctx.resume)
    path = Path(result["checkpoint"])
    best, _ = _load_temporal(path, ctx.device)
    calibrator = fit_calibrator(_net_logits(best, val_set, ctx.device), y_val.tolist(), imb["calibration"])
    update_checkpoint_meta(path, {"calibrator": calibrator.to_dict()})
    report = score(calibrator.probabilities(_net_logits(best, val_set, ctx.device)), val_set, classes, abstain)
    return path, report


def _load_temporal(path: Path, device: torch.device) -> tuple[ShotNet, dict]:
    ckpt = load_checkpoint(path)
    meta = ckpt["meta"]
    model = ShotNet(seq_channels(meta["model"]) + NET_FLAGS, len(meta["classes"]), int(meta["model"]["hidden"]), float(meta["model"]["dropout"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


# ---------- tree model ----------

def _lgbm_logits(booster, x: np.ndarray, present: list[int], k: int) -> np.ndarray:
    """Log-probabilities over all classes (classes absent from training get a very low score)."""
    out = np.full((len(x), k), np.log(1e-9), dtype=np.float64)
    if len(x):
        p = np.asarray(booster.predict(x)).reshape(len(x), -1)
        out[:, present] = np.log(np.clip(p, 1e-9, 1.0))
    return out


def _train_lgbm(ctx: RunContext, settings: TrainSettings, model_cfg: dict, imb: dict, classes: list[str], abstain: float,
                train_set: ShotSet, val_set: ShotSet, y_train: np.ndarray, y_val: np.ndarray, weights: np.ndarray,
                meta: dict) -> tuple[Path, dict]:
    import lightgbm as lgb

    k = len(classes)
    present = sorted(set(y_train.tolist()))
    if len(present) < 3:
        raise ValueError(f"the tree model needs at least 3 classes in the training split, got {[classes[i] for i in present]}")
    remap = {c: i for i, c in enumerate(present)}
    x_train, x_val = train_set.tabular(), val_set.tabular()
    in_val = np.array([y in remap for y in y_val])
    model = lgb.LGBMClassifier(
        objective="multiclass", n_estimators=int(model_cfg["n_estimators"]), learning_rate=float(model_cfg["learning_rate"]),
        num_leaves=int(model_cfg["num_leaves"]), min_child_samples=int(model_cfg["min_child_samples"]),
        subsample=float(model_cfg["subsample"]), subsample_freq=1, colsample_bytree=float(model_cfg["colsample_bytree"]),
        reg_lambda=float(model_cfg["reg_lambda"]), random_state=settings.seed, n_jobs=-1, verbose=-1)
    fit_args: dict = {"sample_weight": weights[y_train]}
    callbacks = [lgb.log_evaluation(0)]
    if in_val.sum() >= 2 and len(set(y_val[in_val].tolist())) >= 2:
        fit_args["eval_set"] = [(x_val[in_val], np.array([remap[y] for y in y_val[in_val]]))]
        callbacks.append(lgb.early_stopping(int(model_cfg["early_stopping_rounds"]), verbose=False))
    model.fit(x_train, np.array([remap[y] for y in y_train]), callbacks=callbacks, **fit_args)
    booster = model.booster_
    calibrator = fit_calibrator(_lgbm_logits(booster, x_val, present, k), y_val.tolist(), imb["calibration"])
    report = score(calibrator.probabilities(_lgbm_logits(booster, x_val, present, k)), val_set, classes, abstain)
    path = Path(ctx.out_dir) / "lgbm" / "best.json"
    write_json(path, {**meta, "model_type": "lgbm", "present": present, "calibrator": calibrator.to_dict(),
                      "best_iteration": int(getattr(model, "best_iteration_", 0) or 0), "booster": booster.model_to_string()})
    if ctx.logger:
        ctx.logger.log_metrics(report, prefix="val/lgbm/")
    return path, report


def _load_lgbm(path: Path) -> tuple[object, dict]:
    import lightgbm as lgb

    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    return lgb.Booster(model_str=meta.pop("booster")), meta


# ---------- entry points ----------

def _settings(cfg: dict) -> tuple[dict, dict, list[str], float]:
    classes = list(cfg.get("classes") or DEFAULT_CLASSES)
    if UNKNOWN not in classes or len(set(classes)) != len(classes):
        raise ValueError(f"'classes' must be unique and include {UNKNOWN!r}")
    model_cfg = section(cfg, "model", MODEL_DEFAULTS)
    if model_cfg["type"] not in ("auto", "lgbm", "temporal"):
        raise ValueError("model.type must be auto, lgbm or temporal")
    return model_cfg, section(cfg, "imbalance", IMBALANCE_DEFAULTS), classes, float(cfg.get("abstain_threshold", DEFAULT_ABSTAIN))


def train(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    model_cfg, imb, classes, abstain = _settings(cfg)
    settings = TrainSettings.from_dict(section(cfg, "train", {**TRAIN_DEFAULTS, **TRAIN_OVERRIDES}))
    seed_everything(settings.seed)
    train_items = load_split(ctx.data_dir, ctx.split_file, SequenceItem, "train", "train")
    val_items = load_split(ctx.data_dir, ctx.split_file, SequenceItem, "val", "train")
    train_set, skipped = build_shots(ctx.data_dir, train_items, model_cfg, classes)
    val_set, _ = build_shots(ctx.data_dir, val_items, model_cfg, classes)
    if len(train_set) == 0 or len(val_set) == 0:
        raise ValueError(f"need labelled shots in train and val; got {len(train_set)} train, {len(val_set)} val (skipped: {skipped})")
    demoted = demote_rare(train_set.labels, classes, int(imb["min_train_count"]))
    if demoted:
        print(f"note: fewer than {imb['min_train_count']} training examples for {demoted}; trained as {UNKNOWN!r}")
    y_train = np.array([classes.index(c) for c in _relabel(train_set.labels, demoted)], dtype=np.int64)
    y_val_cal = np.array([classes.index(c) for c in _relabel(val_set.labels, demoted)], dtype=np.int64)
    counts = class_counts(y_train.tolist(), len(classes))
    weights = class_weights(counts, imb["loss_weights"], max_ratio=float(imb["max_ratio"]))
    meta = {"component": "shot_classification", "model": model_cfg, "imbalance": imb, "classes": classes, "abstain_threshold": abstain,
            "demoted_classes": demoted, "train_class_counts": {c: int(n) for c, n in zip(classes, counts)},
            "class_weights": {c: round(float(w), 4) for c, w in zip(classes, weights)}, "lineage": ctx.lineage}
    args = (ctx, settings, model_cfg, imb, classes, abstain, train_set, val_set, y_train, y_val_cal, weights, meta)
    candidates: dict[str, tuple[Path, dict]] = {}
    if model_cfg["type"] in ("auto", "lgbm"):
        candidates["lgbm"] = _train_lgbm(*args)
    if model_cfg["type"] in ("auto", "temporal"):
        candidates["temporal"] = _train_temporal(*args)
    for name, (_, rep) in candidates.items():
        print(f"{name:<9} val macro-F1 {rep['macro_f1']:.4f}  unknown rate {rep['unknown_rate']:.4f}  ECE {rep['ece']:.4f}", flush=True)
    chosen = max(candidates, key=lambda n: (candidates[n][1]["macro_f1"], -candidates[n][1]["ece"]))
    path, report = candidates[chosen]
    return {"best": report["macro_f1"], "metrics": report, "checkpoint": str(path), "model_type": chosen,
            "candidates": {n: {"checkpoint": str(p), "macro_f1": r["macro_f1"]} for n, (p, r) in candidates.items()},
            "train_shots": len(train_set), "val_shots": len(val_set), "skipped": skipped, "demoted_classes": demoted}


class ShotClassifier:
    """A trained classifier of either type, with its calibrator: features in, calibrated probabilities out."""

    def __init__(self, checkpoint: Path, device: torch.device):
        self.device = device
        if Path(checkpoint).suffix == ".json":
            self.booster, self.meta = _load_lgbm(Path(checkpoint))
            self.net = None
        else:
            self.net, self.meta = _load_temporal(Path(checkpoint), device)
            self.booster = None
        self.classes: list[str] = self.meta["classes"]
        self.calibrator = Calibrator.from_dict(self.meta.get("calibrator"))

    def probabilities(self, shots: ShotSet) -> np.ndarray:
        if self.net is not None:
            logits = _net_logits(self.net, shots, self.device)
        else:
            x = shots.tabular() if len(shots) else np.zeros((0, 1), np.float32)
            logits = _lgbm_logits(self.booster, x, self.meta["present"], len(self.classes))
        return self.calibrator.probabilities(logits) if len(shots) else np.zeros((0, len(self.classes)))

    def classify(self, mf: F_.MatchFeatures, contacts: list[dict]) -> list[dict]:
        """contacts: [{t_ms, slot, shot_index (optional)}] sorted by time -> class, confidence per contact."""
        nb = window_steps(self.meta["model"])[0]
        seqs, ctxs = [], []
        for i, c in enumerate(contacts):
            prev_gap = (c["t_ms"] - contacts[i - 1]["t_ms"]) / 1000 if i > 0 else None
            next_gap = (contacts[i + 1]["t_ms"] - c["t_ms"]) / 1000 if i + 1 < len(contacts) else None
            seq, ctx = window(mf, c["t_ms"], c["slot"], self.meta["model"], c.get("shot_index"), prev_gap, next_gap)
            seqs.append(seq); ctxs.append(ctx)
        shots = ShotSet(seqs, ctxs, [UNKNOWN] * len(seqs), [""] * len(seqs), nb)
        prob = self.probabilities(shots)
        names, conf, _ = predict_names(prob, self.classes, float(self.meta["abstain_threshold"]))
        return [{"shot_class": n, "confidence": float(c)} for n, c in zip(names, conf)]


def evaluate(ctx: RunContext, checkpoint: Path, split: str, purpose: str = "report") -> dict:
    clf = ShotClassifier(Path(checkpoint), ctx.device)
    items = load_split(ctx.data_dir, ctx.split_file, SequenceItem, split, purpose)  # type: ignore[arg-type]
    shots, skipped = build_shots(ctx.data_dir, items, clf.meta["model"], clf.classes)
    if len(shots) == 0:
        raise ValueError(f"no labelled shots in split {split!r} (skipped: {skipped})")
    report = score(clf.probabilities(shots), shots, clf.classes, float(clf.meta["abstain_threshold"]))
    report.update({"split": split, "checkpoint": str(checkpoint), "model_type": clf.meta["model_type"],
                   "demoted_classes": clf.meta["demoted_classes"], "skipped": skipped})
    return report
