"""Rally segmentation: a per-frame "in rally" classifier over the match features, turned into
rally start / end times.

Model      temporal network (dilated convolutions + bidirectional GRU) at about 10 fps.
Imbalance  the share of in-rally frames is measured on the training split and used as the
           positive weight of the loss.
Decoding   smooth the probability, threshold it, merge rallies separated by a short gap and
           drop very short ones. The threshold is tuned on val and stored with the checkpoint.
Metrics    boundary precision / recall / F1 within `tolerance_ms`, and the timing error of the
           matched starts and ends; pooled over videos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import features as F_
from .. import metrics
from ..datasets import SequenceItem, load_split
from ..engine import (TRAIN_DEFAULTS, Trainer, TrainSettings, load_checkpoint, make_loader, seed_everything,
                      update_checkpoint_meta)
from ..imbalance import binary_pos_weight
from ..runlog import section
from . import RunContext
from .sequence import NET_DEFAULTS, CropDataset, LoadedItem, TemporalNet, predict_sequence

MODEL_DEFAULTS = {**NET_DEFAULTS, "fps": 10.0, "crop_s": 90.0}
DECODE_DEFAULTS = {"smooth_ms": 500, "min_rally_ms": 1500, "merge_gap_ms": 1500, "threshold": None}
TRAIN_OVERRIDES = {"epochs": 60, "batch_size": 16, "lr": 2e-3, "warmup_steps": 100, "monitor": "boundary_f1", "mode": "max",
                   "patience": 15, "amp": False, "workers": 0}
THRESHOLD_GRID = [round(0.2 + 0.05 * i, 2) for i in range(13)]  # 0.20 .. 0.80
DEFAULT_TOLERANCE_MS = 1000


def frame_labels(t_ms: np.ndarray, rallies) -> np.ndarray:
    y = np.zeros(len(t_ms), dtype=np.float32)
    for r in rallies:
        y[(t_ms >= r.start_ms) & (t_ms < r.end_ms)] = 1.0
    return y


def decode_rallies(prob: np.ndarray, t_ms: np.ndarray, threshold: float, decode: dict) -> list[tuple[int, int]]:
    """Per-frame probabilities -> [(start_ms, end_ms)]."""
    if len(prob) < 2:
        return []
    dt = float(np.median(np.diff(t_ms)))
    k = max(1, int(round(decode["smooth_ms"] / dt)))
    if k > 1:
        k += (k + 1) % 2  # odd window, so the average stays centred
        padded = np.pad(prob, k // 2, mode="edge")
        prob = np.convolve(padded, np.ones(k) / k, mode="valid")
    on = prob >= threshold
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    segs = [[int(t_ms[a]), int(t_ms[b - 1] + dt)] for a, b in zip(edges[::2], edges[1::2])]
    merged: list[list[int]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= decode["merge_gap_ms"]:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= decode["min_rally_ms"]]


def score_items(items: list[LoadedItem], probs: list[np.ndarray], decode: dict, tol_ms: int, threshold: float | None) -> dict:
    gts = [[(r.start_ms, r.end_ms) for r in it.item.rallies or []] for it in items]

    def at(thr: float) -> dict:
        starts, ends = [], []
        for it, prob, gt in zip(items, probs, gts):
            pred = decode_rallies(np.where(it.known, prob, 0.0), it.t_ms, thr, decode)
            r = metrics.rally_boundary_scores(gt, pred, tol_ms)
            starts.append(r["start"])
            ends.append(r["end"])
        s, e = metrics.pool_event_scores(starts), metrics.pool_event_scores(ends)
        tp, fp, fn = s["tp"] + e["tp"], s["fp"] + e["fp"], s["fn"] + e["fn"]
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return {"boundary_precision": round(p, 4), "boundary_recall": round(rec, 4),
                "boundary_f1": round(2 * p * rec / (p + rec), 4) if p + rec else 0.0, "start": s, "end": e}

    tuned = threshold is None
    if tuned:
        rows = [at(t) for t in THRESHOLD_GRID]
        threshold = THRESHOLD_GRID[metrics.plateau_argmax([r["boundary_f1"] for r in rows])]
    known = np.concatenate([it.known for it in items])
    y = np.concatenate([frame_labels(it.t_ms, it.item.rallies or []) for it in items])[known]
    p_all = np.concatenate(probs)[known]
    return {**at(threshold), "threshold": threshold, "threshold_tuned_here": tuned, "tolerance_ms": tol_ms,
            "frame_accuracy": round(float(((p_all >= threshold) == (y > 0.5)).mean()), 4) if len(y) else 0.0,
            "n_rallies": sum(len(g) for g in gts), "n_videos": len(items)}


def _load_items(ctx: RunContext, split: str, purpose: str, fps: float) -> list[LoadedItem]:
    items = load_split(ctx.data_dir, ctx.split_file, SequenceItem, split, purpose)  # type: ignore[arg-type]
    missing = [it.item_id for it in items if it.rallies is None]
    if missing:
        raise ValueError(f"items without a 'rallies' list (use [] for a video with none): {missing[:5]}")
    return [LoadedItem(ctx.data_dir, it, fps) for it in items]


def _predict(model: TemporalNet, items: list[LoadedItem], device: torch.device) -> list[np.ndarray]:
    return [1.0 / (1.0 + np.exp(-predict_sequence(model, it.x, device)["rally"][:, 0])) for it in items]


def train(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    model_cfg = section(cfg, "model", MODEL_DEFAULTS)
    decode = section(cfg, "decode", DECODE_DEFAULTS)
    settings = TrainSettings.from_dict(section(cfg, "train", {**TRAIN_DEFAULTS, **TRAIN_OVERRIDES}))
    tol_ms = int(cfg.get("tolerance_ms", DEFAULT_TOLERANCE_MS))
    seed_everything(settings.seed)
    train_items = _load_items(ctx, "train", "train", model_cfg["fps"])
    val_items = _load_items(ctx, "val", "train", model_cfg["fps"])
    if not train_items or not val_items:
        raise ValueError(f"need train and val videos; got {len(train_items)} train, {len(val_items)} val")
    arrays = [{"y": frame_labels(it.t_ms, it.item.rallies), "known": it.known.astype(np.float32)} for it in train_items]
    pos = sum(float((a["y"] * a["known"]).sum()) for a in arrays)
    total = sum(float(a["known"].sum()) for a in arrays)
    pos_weight = binary_pos_weight(int(pos), int(total - pos))
    length = max(16, int(round(model_cfg["crop_s"] * train_items[0].mf.fps)))
    crops = max(settings.batch_size * 4, int(2 * total / length))
    train_ds = CropDataset(train_items, arrays, length, crops, augment=True)
    train_loader = make_loader(train_ds, settings.batch_size, shuffle=False, workers=settings.workers, seed=settings.seed, drop_last=True)
    net_cfg = {k: model_cfg[k] for k in NET_DEFAULTS}
    model = TemporalNet(F_.TIMELINE_DIM, {"rally": 1}, **net_cfg)
    weight = torch.tensor(pos_weight)

    def step(m: nn.Module, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
        logits = m(batch["x"].to(device))["rally"][..., 0].float()
        mask = (batch["known"] * batch["valid"]).to(device)
        loss = F.binary_cross_entropy_with_logits(logits, batch["y"].to(device), pos_weight=weight.to(device), reduction="none")
        return (loss * mask).sum() / mask.sum().clamp_min(1.0), {}

    def validate(m: nn.Module) -> dict:
        return score_items(val_items, _predict(m, val_items, ctx.device), decode, tol_ms, decode["threshold"])

    meta = {"component": "rally_segmentation", "model": model_cfg, "decode": decode, "tolerance_ms": tol_ms,
            "pos_weight": pos_weight, "in_rally_share": round(pos / total, 4) if total else None, "lineage": ctx.lineage}
    trainer = Trainer(model, settings, ctx.out_dir, ctx.device, ctx.logger)
    result = trainer.fit(train_loader, step, validate, meta=meta, resume=ctx.resume)
    update_checkpoint_meta(Path(result["checkpoint"]), {"threshold": result["metrics"]["threshold"]})
    return {**result, "train_videos": len(train_items), "val_videos": len(val_items), "pos_weight": pos_weight}


def load_model(checkpoint: Path, device: torch.device) -> tuple[TemporalNet, dict]:
    ckpt = load_checkpoint(checkpoint)
    meta = ckpt["meta"]
    model = TemporalNet(F_.TIMELINE_DIM, {"rally": 1}, **{k: meta["model"][k] for k in NET_DEFAULTS})
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


def predict_rallies(model: TemporalNet, meta: dict, mf: F_.MatchFeatures, device: torch.device) -> list[tuple[int, int]]:
    """Rallies of one video from its features (used by the inference pipeline)."""
    mf = mf.decimate(meta["model"]["fps"])
    prob = 1.0 / (1.0 + np.exp(-predict_sequence(model, F_.timeline_features(mf), device)["rally"][:, 0]))
    return decode_rallies(prob, mf.t_ms, meta["threshold"], meta["decode"])


def evaluate(ctx: RunContext, checkpoint: Path, split: str, purpose: str = "report") -> dict:
    model, meta = load_model(Path(checkpoint), ctx.device)
    if meta.get("threshold") is None:
        raise ValueError("the checkpoint has no decision threshold; it is written at the end of `pbml train`")
    items = _load_items(ctx, split, purpose, meta["model"]["fps"])
    if not items:
        raise ValueError(f"no videos in split {split!r}")
    report = score_items(items, _predict(model, items, ctx.device), meta["decode"], int(meta["tolerance_ms"]), meta["threshold"])
    report.update({"split": split, "checkpoint": str(checkpoint)})
    return report
