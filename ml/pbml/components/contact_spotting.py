"""Contact spotting: when the ball is hit, and by which player.

Model      temporal network at about 30 fps with two heads: a contact "heatmap" over time and a
           4-way hitter classifier (one output per player slot).
Imbalance  a contact is one frame in dozens. The time target is a narrow Gaussian around each
           contact trained with the soft-target focal loss, which silences the easy background
           frames; the hitter loss only counts frames at a contact whose hitter is known.
Decoding   local maxima of the contact probability above a threshold (tuned on val), refined to
           sub-frame time; the hitter is the most likely slot at that moment.
Metrics    event precision / recall / F1 within `tolerance_ms`, mean timing error of the matched
           contacts, and hitter accuracy over matched contacts whose true hitter is known.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import features as F_
from .. import metrics
from ..datasets import SequenceItem, Span, load_split
from ..engine import (TRAIN_DEFAULTS, Trainer, TrainSettings, load_checkpoint, make_loader, seed_everything,
                      update_checkpoint_meta)
from ..imaging import _log_parabola, heatmap_loss
from ..runlog import section
from . import RunContext
from .sequence import NET_DEFAULTS, CropDataset, LoadedItem, TemporalNet, predict_sequence, span_mask

MODEL_DEFAULTS = {**NET_DEFAULTS, "fps": 30.0, "crop_s": 8.0, "sigma_frames": 1.0, "hitter_weight": 0.5, "span_margin_ms": 500}
DECODE_DEFAULTS = {"min_separation_ms": 150, "threshold": None}
TRAIN_OVERRIDES = {"epochs": 80, "batch_size": 32, "lr": 2e-3, "warmup_steps": 100, "monitor": "f1", "mode": "max",
                   "patience": 15, "amp": False, "workers": 0}
THRESHOLD_GRID = [round(0.15 + 0.05 * i, 2) for i in range(15)]  # 0.15 .. 0.85
DEFAULT_TOLERANCE_MS = 200
NO_HITTER = -100  # ignored by cross-entropy


def contact_mask(item: SequenceItem, t_ms: np.ndarray, margin_ms: int) -> np.ndarray:
    """Frames whose contact labels are complete: the labelled spans, else the rallies (plus a
    margin), else the whole video."""
    if item.labelled_spans is not None:
        return span_mask(t_ms, item.labelled_spans)
    if item.rallies is not None:
        return span_mask(t_ms, [Span(start_ms=r.start_ms, end_ms=r.end_ms) for r in item.rallies], margin_ms)
    return np.ones(len(t_ms), dtype=bool)


def hitter_slot(item: SequenceItem, mf: F_.MatchFeatures, track_id: str | None) -> int | None:
    return None if track_id is None else mf.track_slots.get(str(track_id))


def targets(it: LoadedItem, sigma: float) -> dict[str, np.ndarray]:
    t = len(it)
    heat = np.zeros(t, dtype=np.float32)
    hitter = np.full(t, NO_HITTER, dtype=np.int64)
    idx = np.arange(t, dtype=np.float32)
    for ev in it.item.events or []:
        c = it.mf.frame_at(ev.timestamp_ms)
        lo, hi = max(0, int(c - 4 * sigma)), min(t, int(c + 4 * sigma) + 2)
        heat[lo:hi] = np.maximum(heat[lo:hi], np.exp(-((idx[lo:hi] - c) ** 2) / (2 * sigma * sigma)))
        slot = hitter_slot(it.item, it.mf, ev.actor_track_id)
        if slot is not None:
            f = int(round(c))
            hitter[max(0, f - 1):min(t, f + 2)] = slot
    return {"heat": heat, "hitter": hitter, "known": it.known.astype(np.float32)}


def _permute_target(out: dict[str, np.ndarray], perm: list[int]) -> dict[str, np.ndarray]:
    """After a slot permutation, new slot k holds old slot perm[k]; re-map the hitter labels."""
    new_of_old = np.empty(F_.SLOTS, dtype=np.int64)
    new_of_old[perm] = np.arange(F_.SLOTS)
    hitter = out["hitter"].copy()
    ok = hitter >= 0
    hitter[ok] = new_of_old[hitter[ok]]
    return {**out, "hitter": hitter}


def decode_contacts(prob: np.ndarray, hitter_logits: np.ndarray, mf: F_.MatchFeatures, threshold: float,
                    min_separation_ms: float) -> list[dict]:
    """[{t_ms, score, slot, slot_confidence}] sorted by time."""
    t = len(prob)
    order = [i for i in np.argsort(-prob) if prob[i] >= threshold]
    dt = 1000.0 / mf.fps
    taken: list[int] = []
    for i in order:
        left = prob[i - 1] if i > 0 else -1.0
        right = prob[i + 1] if i + 1 < t else -1.0
        if prob[i] < left or prob[i] < right:
            continue  # not a local maximum
        if any(abs(i - j) * dt < min_separation_ms for j in taken):
            continue
        taken.append(int(i))
    out = []
    for i in sorted(taken):
        off = _log_parabola(float(prob[i - 1]), float(prob[i]), float(prob[i + 1])) if 0 < i < t - 1 else None
        z = hitter_logits[i] - hitter_logits[i].max()
        p = np.exp(z) / np.exp(z).sum()
        out.append({"t_ms": mf.time_at(i + (off or 0.0)), "score": float(prob[i]), "slot": int(np.argmax(p)),
                    "slot_confidence": float(p.max())})
    return out


def score_items(items: list[LoadedItem], outputs: list[dict[str, np.ndarray]], decode: dict, tol_ms: int,
                threshold: float | None) -> dict:
    probs = [np.where(it.known, 1.0 / (1.0 + np.exp(-o["contact"][:, 0])), 0.0) for it, o in zip(items, outputs)]
    gts = []
    for it in items:
        evs = [e for e in it.item.events or [] if it.known[int(round(it.mf.frame_at(e.timestamp_ms)))]]
        gts.append(([e.timestamp_ms for e in evs], [hitter_slot(it.item, it.mf, e.actor_track_id) for e in evs]))

    def at(thr: float) -> dict:
        parts, hit_ok, hit_n = [], 0, 0
        for it, prob, out, (gt_t, gt_h) in zip(items, probs, outputs, gts):
            pred = decode_contacts(prob, out["hitter"], it.mf, thr, decode["min_separation_ms"])
            pred_t = [p["t_ms"] for p in pred]
            parts.append(metrics.match_events(gt_t, pred_t, tol_ms))
            for gi, pi in metrics.match_event_pairs(gt_t, pred_t, tol_ms):
                if gt_h[gi] is not None:
                    hit_n += 1
                    hit_ok += int(pred[pi]["slot"] == gt_h[gi])
        pooled = metrics.pool_event_scores(parts)
        return {**pooled, "hitter_accuracy": round(hit_ok / hit_n, 4) if hit_n else None, "n_hitter_scored": hit_n}

    tuned = threshold is None
    if tuned:
        rows = [at(t) for t in THRESHOLD_GRID]
        threshold = THRESHOLD_GRID[metrics.plateau_argmax([r["f1"] for r in rows])]
    return {**at(threshold), "threshold": threshold, "threshold_tuned_here": tuned, "tolerance_ms": tol_ms,
            "n_contacts": sum(len(g[0]) for g in gts), "n_videos": len(items)}


def _load_items(ctx: RunContext, split: str, purpose: str, model_cfg: dict) -> list[LoadedItem]:
    items = load_split(ctx.data_dir, ctx.split_file, SequenceItem, split, purpose)  # type: ignore[arg-type]
    missing = [it.item_id for it in items if it.events is None]
    if missing:
        raise ValueError(f"items without an 'events' list (use [] for a video with none): {missing[:5]}")
    loaded = [LoadedItem(ctx.data_dir, it, model_cfg["fps"]) for it in items]
    for it in loaded:
        it.known = contact_mask(it.item, it.t_ms, int(model_cfg["span_margin_ms"]))
    return loaded


def _heads() -> dict[str, int]:
    return {"contact": 1, "hitter": F_.SLOTS}


def train(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    model_cfg = section(cfg, "model", MODEL_DEFAULTS)
    decode = section(cfg, "decode", DECODE_DEFAULTS)
    settings = TrainSettings.from_dict(section(cfg, "train", {**TRAIN_DEFAULTS, **TRAIN_OVERRIDES}))
    tol_ms = int(cfg.get("tolerance_ms", DEFAULT_TOLERANCE_MS))
    seed_everything(settings.seed)
    train_items = _load_items(ctx, "train", "train", model_cfg)
    val_items = _load_items(ctx, "val", "train", model_cfg)
    if not train_items or not val_items:
        raise ValueError(f"need train and val videos; got {len(train_items)} train, {len(val_items)} val")
    arrays = [targets(it, float(model_cfg["sigma_frames"])) for it in train_items]
    n_contacts = sum(len(it.item.events or []) for it in train_items)
    if n_contacts == 0:
        raise ValueError("the training split has no contacts")
    unmapped = sum(1 for it in train_items for e in it.item.events or []
                   if e.actor_track_id is not None and hitter_slot(it.item, it.mf, e.actor_track_id) is None)
    if unmapped:
        print(f"note: {unmapped} contact(s) name a hitter track that is not in the features' track_slots; their hitter is ignored")
    total = sum(float(a["known"].sum()) for a in arrays)
    length = max(16, int(round(model_cfg["crop_s"] * train_items[0].mf.fps)))
    crops = max(settings.batch_size * 4, int(2 * total / length))
    train_ds = CropDataset(train_items, arrays, length, crops, augment=True, permute_target=_permute_target)
    train_loader = make_loader(train_ds, settings.batch_size, shuffle=False, workers=settings.workers, seed=settings.seed, drop_last=True)
    model = TemporalNet(F_.TIMELINE_DIM, _heads(), **{k: model_cfg[k] for k in NET_DEFAULTS})
    nn.init.constant_(model.heads["contact"].bias, -3.0)
    hitter_weight = float(model_cfg["hitter_weight"])

    def step(m: nn.Module, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
        out = m(batch["x"].to(device))
        mask = (batch["known"] * batch["valid"]).to(device)
        event = heatmap_loss(out["contact"][..., 0], batch["heat"].to(device), mask)
        hitter = batch["hitter"].to(device)
        hitter = torch.where(mask > 0, hitter, torch.full_like(hitter, NO_HITTER))
        if (hitter >= 0).any():
            who = F.cross_entropy(out["hitter"].float().reshape(-1, F_.SLOTS), hitter.reshape(-1), ignore_index=NO_HITTER)
        else:
            who = out["hitter"].sum() * 0.0
        return event + hitter_weight * who, {"event_loss": float(event.detach()), "hitter_loss": float(who.detach())}

    def validate(m: nn.Module) -> dict:
        outputs = [predict_sequence(m, it.x, ctx.device) for it in val_items]
        return score_items(val_items, outputs, decode, tol_ms, decode["threshold"])

    meta = {"component": "contact_spotting", "model": model_cfg, "decode": decode, "tolerance_ms": tol_ms, "lineage": ctx.lineage}
    trainer = Trainer(model, settings, ctx.out_dir, ctx.device, ctx.logger)
    result = trainer.fit(train_loader, step, validate, meta=meta, resume=ctx.resume)
    update_checkpoint_meta(Path(result["checkpoint"]), {"threshold": result["metrics"]["threshold"]})
    return {**result, "train_videos": len(train_items), "val_videos": len(val_items), "train_contacts": n_contacts}


def load_model(checkpoint: Path, device: torch.device) -> tuple[TemporalNet, dict]:
    ckpt = load_checkpoint(checkpoint)
    meta = ckpt["meta"]
    model = TemporalNet(F_.TIMELINE_DIM, _heads(), **{k: meta["model"][k] for k in NET_DEFAULTS})
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


def predict_contacts(model: TemporalNet, meta: dict, mf: F_.MatchFeatures, device: torch.device) -> list[dict]:
    """Contacts of one video from its features (used by the inference pipeline)."""
    mf = mf.decimate(meta["model"]["fps"])
    out = predict_sequence(model, F_.timeline_features(mf), device)
    prob = 1.0 / (1.0 + np.exp(-out["contact"][:, 0]))
    return decode_contacts(prob, out["hitter"], mf, meta["threshold"], meta["decode"]["min_separation_ms"])


def evaluate(ctx: RunContext, checkpoint: Path, split: str, purpose: str = "report") -> dict:
    model, meta = load_model(Path(checkpoint), ctx.device)
    if meta.get("threshold") is None:
        raise ValueError("the checkpoint has no decision threshold; it is written at the end of `pbml train`")
    items = _load_items(ctx, split, purpose, meta["model"])
    if not items:
        raise ValueError(f"no videos in split {split!r}")
    outputs = [predict_sequence(model, it.x, ctx.device) for it in items]
    report = score_items(items, outputs, meta["decode"], int(meta["tolerance_ms"]), meta["threshold"])
    report.update({"split": split, "checkpoint": str(checkpoint)})
    return report
