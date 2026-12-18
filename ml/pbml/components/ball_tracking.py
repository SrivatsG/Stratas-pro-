"""Ball tracking: a TrackNet-style heatmap network over three consecutive frames.

Model      U-Net; input is three stacked frames plus the clip's median background (the camera
           is fixed, so anything that differs from the background is a player or the ball);
           output is one ball heatmap per input frame at full working resolution.
Training   random crops at working resolution, most of them containing the ball, so a ball of a
           few pixels is never shrunk away; soft-target focal loss; occluded and unlabelled
           frames are masked out of the loss; frames labelled "out" are trained as empty maps.
Inference  full frames; every frame is predicted in up to three overlapping windows and the
           heatmaps are averaged.
Metrics    recall = correctly located visible balls / visible balls; precision = correct
           detections / all detections (a detection in the wrong place counts against both);
           localisation_mean_px over the correct ones. Pixel distances are reported at a
           1920-pixel-wide reference frame so videos of different resolution are comparable.
           The detection threshold is tuned on val and stored with the checkpoint.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .. import imaging, metrics
from ..datasets import BallClip, list_frames, load_split
from ..engine import (TRAIN_DEFAULTS, Trainer, TrainSettings, load_checkpoint, make_loader, seed_everything,
                      update_checkpoint_meta)
from ..runlog import section
from . import RunContext

REFERENCE_WIDTH = 1920.0
WINDOW = 3

MODEL_DEFAULTS = {"base_channels": 32, "frame_width": 1280, "crop": [288, 512], "sigma": 2.5, "background": True,
                  "init": None}  # init: a ball_tracking checkpoint to start from (e.g. one pretrained on padel footage)
AUGMENT_DEFAULTS = {"scale": [0.85, 1.15], "hflip": 0.5, "ball_crop_prob": 0.8, "brightness": 0.2, "contrast": 0.2, "saturation": 0.2}
EVAL_DEFAULTS = {"match_radius_px": 12.0, "stride": 1, "train_stride": 3, "threshold": None}
TRAIN_OVERRIDES = {"epochs": 60, "batch_size": 4, "accumulate": 2, "lr": 1e-3, "warmup_steps": 300, "monitor": "f1", "mode": "max", "patience": 12}
THRESHOLD_GRID = [round(0.15 + 0.05 * i, 2) for i in range(15)]  # 0.15 .. 0.85


def _block(cin: int, cout: int, n: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(n):
        layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class BallNet(nn.Module):
    """U-Net with three down / up stages; works on any input size."""

    def __init__(self, in_channels: int, out_frames: int = WINDOW, base: int = 32):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e1, self.e2, self.e3, self.e4 = _block(in_channels, c1, 2), _block(c1, c2, 2), _block(c2, c3, 3), _block(c3, c4, 3)
        self.d3, self.d2, self.d1 = _block(c4 + c3, c3, 3), _block(c3 + c2, c2, 2), _block(c2 + c1, c1, 2)
        self.out = nn.Conv2d(c1, out_frames, 1)
        nn.init.constant_(self.out.bias, -3.0)  # start near "no ball anywhere"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        x4 = self.e4(F.max_pool2d(x3, 2))
        y = self.d3(torch.cat([F.interpolate(x4, size=x3.shape[-2:], mode="nearest"), x3], dim=1))
        y = self.d2(torch.cat([F.interpolate(y, size=x2.shape[-2:], mode="nearest"), x2], dim=1))
        y = self.d1(torch.cat([F.interpolate(y, size=x1.shape[-2:], mode="nearest"), x1], dim=1))
        return self.out(y)


def in_channels(model_cfg: dict) -> int:
    return 3 * WINDOW + (3 if model_cfg["background"] else 0)


def working_size(src_wh: tuple[int, int], frame_width: int) -> tuple[int, int]:
    w, h = src_wh
    return int(frame_width), max(8, int(round(h * frame_width / w)))


def clip_background(dataset_dir: Path, clip: BallClip, frames: list[Path]) -> np.ndarray:
    """Median of up to 25 evenly spaced frames of the clip, at source resolution (cached on disk)."""
    cache = Path(dataset_dir) / ".cache" / "background" / f"{clip.clip_id}.png"
    if cache.exists():
        return imaging.read_rgb(cache)
    idx = np.unique(np.linspace(0, len(frames) - 1, num=min(25, len(frames))).round().astype(int))
    bg = np.median(np.stack([imaging.read_rgb(frames[i]) for i in idx]), axis=0).astype(np.uint8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    if ok:
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
        buf.tofile(str(tmp))
        os.replace(tmp, cache)
    return bg


def _stack(frames: list[np.ndarray], background: np.ndarray | None) -> torch.Tensor:
    planes = frames + ([background] if background is not None else [])
    x = np.concatenate([p.astype(np.float32) / 255.0 for p in planes], axis=2)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class BallCropDataset(torch.utils.data.Dataset):
    """Training samples: three consecutive frames, randomly cropped around (usually) the ball."""

    def __init__(self, root: Path, clips: list[BallClip], model_cfg: dict, augment: dict):
        self.root, self.clips, self.cfg, self.augment = Path(root), clips, model_cfg, augment
        self.frames = [list_frames(root, c) for c in clips]
        self.labels = [{p.frame: p for p in c.ball} for c in clips]
        self.index: list[tuple[int, int]] = []
        for ci, (clip, frames) in enumerate(zip(clips, self.frames)):
            bad = [f for f in self.labels[ci] if f >= len(frames)]
            if bad:
                raise ValueError(f"clip {clip.clip_id}: label on frame {bad[0]} but the clip has {len(frames)} frames")
            for t in range(1, len(frames) - 1):
                if any(f in self.labels[ci] and self.labels[ci][f].vis != "occluded" for f in (t - 1, t, t + 1)):
                    self.index.append((ci, t))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        ci, t = self.index[i]
        clip, paths, labels = self.clips[ci], self.frames[ci], self.labels[ci]
        rng = imaging.worker_rng()
        imgs = [imaging.read_rgb(paths[f]) for f in (t - 1, t, t + 1)]
        src_h, src_w = imgs[0].shape[:2]
        ch, cw = int(self.cfg["crop"][0]), int(self.cfg["crop"][1])
        s = self.cfg["frame_width"] / src_w * rng.uniform(*self.augment["scale"])
        full_w, full_h = src_w * s, src_h * s
        visible = [labels[f] for f in (t - 1, t, t + 1) if f in labels and labels[f].vis == "visible"]

        def span(full: float, crop: int) -> tuple[float, float]:
            return (min(0.0, full - crop), max(0.0, full - crop))  # crop origin range that stays on the frame

        (x_lo, x_hi), (y_lo, y_hi) = span(full_w, cw), span(full_h, ch)
        if visible and rng.random() < self.augment["ball_crop_prob"]:
            p = visible[int(rng.integers(len(visible)))]
            margin = 8.0
            bx, by = p.x * s, p.y * s
            x_lo, x_hi = max(x_lo, bx - cw + margin), min(x_hi, bx - margin)
            y_lo, y_hi = max(y_lo, by - ch + margin), min(y_hi, by - margin)
            if x_lo > x_hi:
                x_lo = x_hi = float(np.clip(bx - cw / 2, *span(full_w, cw)))
            if y_lo > y_hi:
                y_lo = y_hi = float(np.clip(by - ch / 2, *span(full_h, ch)))
        x0, y0 = rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)
        m = np.array([[s, 0, -x0], [0, s, -y0], [0, 0, 1]], dtype=np.float64)
        if rng.random() < self.augment["hflip"]:
            m = np.array([[-1, 0, cw], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ m
        jitter = imaging.draw_photometric(rng, self.augment["brightness"], self.augment["contrast"], self.augment["saturation"])
        planes = [imaging.apply_photometric(imaging.warp_image(img, m, (cw, ch)), jitter) for img in imgs]
        background = None
        if self.cfg["background"]:
            bg = clip_background(self.root, clip, paths)
            background = imaging.apply_photometric(imaging.warp_image(bg, m, (cw, ch)), jitter)
        target = np.zeros((WINDOW, ch, cw), dtype=np.float32)
        mask = np.zeros(WINDOW, dtype=np.float32)
        for k, f in enumerate((t - 1, t, t + 1)):
            p = labels.get(f)
            if p is None or p.vis == "occluded":
                continue
            mask[k] = 1.0
            if p.vis == "visible":
                x, y = imaging.warp_points(np.array([[p.x, p.y]]), m)[0]
                if -3 * self.cfg["sigma"] < x < cw + 3 * self.cfg["sigma"] and -3 * self.cfg["sigma"] < y < ch + 3 * self.cfg["sigma"]:
                    imaging.render_gaussian(target[k], x, y, self.cfg["sigma"])
        return {"image": _stack(planes, background), "target": torch.from_numpy(target), "mask": torch.from_numpy(mask)}


def _step(model: nn.Module, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
    logits = model(batch["image"].to(device, non_blocking=True))
    mask = batch["mask"].to(device)[:, :, None, None]
    return imaging.heatmap_loss(logits, batch["target"].to(device, non_blocking=True), mask), {}


def predict_clip(model: nn.Module, model_cfg: dict, frames: list[Path], background: np.ndarray | None,
                 device: torch.device, stride: int = 1, amp: bool = True) -> list[tuple[float, float, float]]:
    """Ball candidate per frame as (x, y, score) in source-frame pixels. Needs at least 3 frames."""
    return predict_frames(model, model_cfg, len(frames), lambda i: imaging.read_rgb(frames[i]), background, device, stride, amp)


@torch.no_grad()
def predict_frames(model: nn.Module, model_cfg: dict, n: int, read, background: np.ndarray | None, device: torch.device,
                   stride: int = 1, amp: bool = True, progress=None) -> list[tuple[float, float, float]]:
    """predict_clip for any frame source: `read(i)` returns frame i as RGB and is called with increasing i.

    Used for whole videos, where frames come from a decoder instead of image files.
    """
    if n < WINDOW:
        raise ValueError(f"a clip needs at least {WINDOW} frames, got {n}")
    first = read(0)
    src_h, src_w = first.shape[:2]
    w, h = working_size((src_w, src_h), model_cfg["frame_width"])
    m = imaging.resize_matrix((src_w, src_h), (w, h))
    bg = imaging.warp_image(background, m, (w, h)) if background is not None else None
    starts = list(range(0, n - WINDOW + 1, max(1, stride)))
    if starts[-1] != n - WINDOW:
        starts.append(n - WINDOW)  # make sure the last frames are covered
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    cache: dict[int, np.ndarray] = {0: imaging.warp_image(first, m, (w, h))}
    out: list[tuple[float, float, float] | None] = [None] * n
    use_amp = amp and device.type == "cuda"

    def finish(f: int) -> None:
        x, y, score = imaging.decode_peak(sums.pop(f) / counts.pop(f))
        out[f] = (x * src_w / w, y * src_h / h, score)

    for si, s in enumerate(starts):
        for f in range(s, s + WINDOW):
            if f not in cache:
                cache[f] = imaging.warp_image(read(f), m, (w, h))
        x = _stack([cache[f] for f in range(s, s + WINDOW)], bg).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        prob = torch.sigmoid(logits.float())[0].cpu().numpy()
        for k, f in enumerate(range(s, s + WINDOW)):
            sums[f] = sums[f] + prob[k] if f in sums else prob[k].astype(np.float32)
            counts[f] = counts.get(f, 0) + 1
        nxt = starts[si + 1] if si + 1 < len(starts) else n
        for f in [f for f in sums if f < nxt]:
            finish(f)
        for f in [f for f in cache if f < nxt]:
            del cache[f]
        if progress is not None and si % 50 == 0:
            progress(si / len(starts))
    return out  # type: ignore[return-value]


def collect(model: nn.Module, model_cfg: dict, root: Path, clips: list[BallClip], device: torch.device, stride: int) -> list[dict]:
    """One record per labelled, non-occluded frame: detection score and its distance to the label."""
    records = []
    for clip in clips:
        frames = list_frames(root, clip)
        bg = clip_background(root, clip, frames) if model_cfg["background"] else None
        preds = predict_clip(model, model_cfg, frames, bg, device, stride)
        src_w = imaging.read_rgb(frames[0]).shape[1]
        to_ref = REFERENCE_WIDTH / src_w
        for p in clip.ball:
            if p.vis == "occluded":
                continue
            if p.frame >= len(frames):
                raise ValueError(f"clip {clip.clip_id}: label on frame {p.frame} but the clip has {len(frames)} frames")
            x, y, score = preds[p.frame]
            dist = float(np.hypot(x - p.x, y - p.y) * to_ref) if p.vis == "visible" else None
            records.append({"clip": clip.clip_id, "frame": p.frame, "visible": p.vis == "visible", "score": score, "dist": dist})
    return records


def score_records(records: list[dict], eval_cfg: dict, threshold: float | None) -> dict:
    radius = float(eval_cfg["match_radius_px"])
    n_visible = sum(r["visible"] for r in records)

    def at(thr: float) -> dict:
        tp = [r["dist"] for r in records if r["visible"] and r["score"] >= thr and r["dist"] <= radius]
        detections = sum(r["score"] >= thr for r in records)
        p = len(tp) / detections if detections else 0.0
        rec = len(tp) / n_visible if n_visible else 0.0
        return {"precision": round(p, 4), "recall": round(rec, 4), "f1": round(2 * p * rec / (p + rec), 4) if p + rec else 0.0,
                "localisation_mean_px": round(float(np.mean(tp)), 3) if tp else None, "tp": len(tp), "detections": int(detections)}

    tuned = threshold is None
    if tuned:
        rows = [at(t) for t in THRESHOLD_GRID]
        threshold = THRESHOLD_GRID[metrics.plateau_argmax([r["f1"] for r in rows])]
    return {**at(threshold), "threshold": threshold, "threshold_tuned_here": tuned, "n_visible": int(n_visible),
            "n_frames": len(records), "match_radius_px": radius, "reference_width": REFERENCE_WIDTH}


def train(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    model_cfg = section(cfg, "model", MODEL_DEFAULTS)
    aug_cfg = section(cfg, "augment", AUGMENT_DEFAULTS)
    eval_cfg = section(cfg, "eval", EVAL_DEFAULTS)
    settings = TrainSettings.from_dict(section(cfg, "train", {**TRAIN_DEFAULTS, **TRAIN_OVERRIDES}))
    seed_everything(settings.seed)
    train_clips = load_split(ctx.data_dir, ctx.split_file, BallClip, "train", "train")
    val_clips = load_split(ctx.data_dir, ctx.split_file, BallClip, "val", "train")
    if not train_clips or not val_clips:
        raise ValueError(f"need train and val clips; got {len(train_clips)} train, {len(val_clips)} val")
    train_ds = BallCropDataset(ctx.data_dir, train_clips, model_cfg, aug_cfg)
    train_loader = make_loader(train_ds, settings.batch_size, shuffle=True, workers=settings.workers, seed=settings.seed,
                               drop_last=len(train_ds) > settings.batch_size)
    model = BallNet(in_channels(model_cfg), WINDOW, int(model_cfg["base_channels"]))
    if model_cfg["init"]:
        model.load_state_dict(load_checkpoint(Path(model_cfg["init"]))["model"])

    def validate(m: nn.Module) -> dict:
        return score_records(collect(m, model_cfg, ctx.data_dir, val_clips, ctx.device, eval_cfg["train_stride"]),
                             eval_cfg, eval_cfg["threshold"])

    meta = {"component": "ball_tracking", "model": model_cfg, "eval": eval_cfg, "lineage": ctx.lineage}
    trainer = Trainer(model, settings, ctx.out_dir, ctx.device, ctx.logger)
    result = trainer.fit(train_loader, _step, validate, meta=meta, resume=ctx.resume)
    # final threshold: tuned on val with the full overlapping-window inference used at test time
    model, meta = load_model(Path(result["checkpoint"]), ctx.device)
    final = score_records(collect(model, model_cfg, ctx.data_dir, val_clips, ctx.device, eval_cfg["stride"]), eval_cfg, eval_cfg["threshold"])
    update_checkpoint_meta(Path(result["checkpoint"]), {"threshold": final["threshold"]})
    return {**result, "metrics": final, "train_windows": len(train_ds), "val_clips": len(val_clips)}


def load_model(checkpoint: Path, device: torch.device) -> tuple[BallNet, dict]:
    ckpt = load_checkpoint(checkpoint)
    meta = ckpt["meta"]
    model = BallNet(in_channels(meta["model"]), WINDOW, int(meta["model"]["base_channels"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


def evaluate(ctx: RunContext, checkpoint: Path, split: str, purpose: str = "report") -> dict:
    model, meta = load_model(Path(checkpoint), ctx.device)
    if meta.get("threshold") is None:
        raise ValueError("the checkpoint has no detection threshold; it is written at the end of `pbml train`")
    clips = load_split(ctx.data_dir, ctx.split_file, BallClip, split, purpose)  # type: ignore[arg-type]
    if not clips:
        raise ValueError(f"no clips in split {split!r}")
    report = score_records(collect(model, meta["model"], ctx.data_dir, clips, ctx.device, meta["eval"]["stride"]),
                           meta["eval"], meta["threshold"])
    report.update({"split": split, "checkpoint": str(checkpoint), "clips": len(clips)})
    return report
