"""Court calibration: a keypoint network finds the 12 court landmarks, a RANSAC homography
through them maps the court to the image.

Model      ResNet backbone (ImageNet weights) with a top-down decoder, one heatmap per landmark
           at 1/4 resolution.
Loss       soft-target focal loss on Gaussian targets; landmarks outside the frame are
           trained as empty maps so the network learns to say "not visible".
Output     court -> image homography and its quality. The camera is fixed, so by default one
           homography is fitted per video from the median landmark positions over its frames.
Metrics    reprojection error in source-image pixels between the projected court model and the
           annotators' clicks (mean_px, max_px), and the share of frames that could be calibrated.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from .. import court, imaging
from ..datasets import CourtSample, load_split
from ..engine import TRAIN_DEFAULTS, Trainer, TrainSettings, load_checkpoint, make_loader, seed_everything
from ..runlog import section
from . import RunContext

STRIDE = 4
FAIL_PENALTY_PX = 100.0  # error charged per landmark when no homography could be fitted

MODEL_DEFAULTS = {"backbone": "resnet34", "pretrained": True, "input_size": [544, 960], "sigma": 2.0, "decoder_channels": 128,
                  "init": None}  # init: a court_calibration checkpoint to start from (e.g. one pretrained on public court images)
AUGMENT_DEFAULTS = {"scale": [0.8, 1.2], "translate": 0.08, "hflip": 0.5, "brightness": 0.25, "contrast": 0.25, "saturation": 0.25}
EVAL_DEFAULTS = {"keypoint_threshold": 0.3, "ransac_px": 8.0, "mode": "per_item"}
TRAIN_OVERRIDES = {"epochs": 80, "batch_size": 4, "lr": 5e-4, "backbone_lr_mult": 0.5, "monitor": "score_px", "mode": "min", "patience": 15}

_BACKBONES = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1, (64, 128, 256, 512)),
    "resnet34": (torchvision.models.resnet34, torchvision.models.ResNet34_Weights.IMAGENET1K_V1, (64, 128, 256, 512)),
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.IMAGENET1K_V2, (256, 512, 1024, 2048)),
}


def _conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class KeypointNet(nn.Module):
    """ResNet + top-down decoder -> one heatmap logit map per landmark at 1/4 input resolution."""

    def __init__(self, num_keypoints: int, backbone: str = "resnet34", pretrained: bool = True, channels: int = 128):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(_BACKBONES)}")
        factory, weights, dims = _BACKBONES[backbone]
        net = factory(weights=weights if pretrained else None)
        self.backbone = nn.ModuleDict({
            "stem": nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool),
            "layer1": net.layer1, "layer2": net.layer2, "layer3": net.layer3, "layer4": net.layer4,
        })
        self.lateral = nn.ModuleList([nn.Conv2d(d, channels, 1) for d in dims])
        self.smooth = nn.ModuleList([_conv_bn_relu(channels, channels) for _ in range(3)])
        self.head = nn.Sequential(_conv_bn_relu(channels, channels), nn.Conv2d(channels, num_keypoints, 1))
        nn.init.constant_(self.head[-1].bias, -2.19)  # start at p ~ 0.1 so the focal loss is stable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        x = self.backbone["stem"](x)
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = self.backbone[name](x)
            feats.append(x)
        p = self.lateral[3](feats[3])
        for level in (2, 1, 0):
            lat = self.lateral[level](feats[level])
            p = self.smooth[level](lat + F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False))
        return self.head(p)


class CourtDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, samples: list[CourtSample], input_hw: tuple[int, int], sigma: float,
                 augment: dict | None):
        self.root, self.samples, self.sigma, self.augment = Path(root), samples, sigma, augment
        self.h, self.w = input_hw
        if self.h % 32 or self.w % 32:
            raise ValueError("model.input_size values must be multiples of 32")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        img = imaging.read_rgb(self.root / s.image)
        src_h, src_w = img.shape[:2]
        m = imaging.resize_matrix((src_w, src_h), (self.w, self.h))
        kps = np.asarray(s.keypoints, dtype=np.float64)
        vis = kps[:, 2] > 0
        flipped = False
        if self.augment:
            rng = imaging.worker_rng()
            a, flipped = imaging.random_affine(rng, (self.w, self.h), scale=tuple(self.augment["scale"]),
                                               translate=self.augment["translate"], hflip=self.augment["hflip"])
            m = a @ m
        img = imaging.warp_image(img, m, (self.w, self.h))
        if self.augment:
            img = imaging.photometric(rng, img, self.augment["brightness"], self.augment["contrast"], self.augment["saturation"])
        pts = imaging.warp_points(kps[:, :2], m)
        if flipped:
            pts, vis = pts[court.HFLIP_PERMUTATION], vis[court.HFLIP_PERMUTATION]
        inside = vis & (pts[:, 0] >= 0) & (pts[:, 0] < self.w) & (pts[:, 1] >= 0) & (pts[:, 1] < self.h)
        target = np.zeros((len(kps), self.h // STRIDE, self.w // STRIDE), dtype=np.float32)
        for k in np.flatnonzero(inside):
            imaging.render_gaussian(target[k], pts[k, 0] / STRIDE, pts[k, 1] / STRIDE, self.sigma)
        return {"image": imaging.to_tensor(img, normalise=True), "target": torch.from_numpy(target), "index": i,
                "scale": torch.tensor([src_w / self.w, src_h / self.h], dtype=torch.float64)}


def _step(model: nn.Module, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
    logits = model(batch["image"].to(device, non_blocking=True))
    return imaging.heatmap_loss(logits, batch["target"].to(device, non_blocking=True)), {}


def decode_keypoints(logits: torch.Tensor) -> np.ndarray:
    """(B, K, h, w) heatmap logits -> (B, K, 3) array of [x, y, score] in model-input pixels."""
    prob = torch.sigmoid(logits.detach().float()).cpu().numpy()
    out = np.zeros((prob.shape[0], prob.shape[1], 3), dtype=np.float64)
    for b in range(prob.shape[0]):
        for k in range(prob.shape[1]):
            x, y, score = imaging.decode_peak(prob[b, k])
            out[b, k] = (x * STRIDE, y * STRIDE, score)
    return out


def homography_from_keypoints(kps: np.ndarray, threshold: float, ransac_px: float) -> np.ndarray | None:
    """[x, y, score] per landmark (source-image pixels) -> court-to-image homography, or None."""
    use = kps[:, 2] >= threshold
    fit = court.fit_homography(court.COURT_POINTS[use], kps[use, :2], ransac_px) if use.sum() >= 4 else None
    return None if fit is None else fit[0]


def score_predictions(samples: list[CourtSample], kps: np.ndarray, eval_cfg: dict) -> dict:
    """Reprojection error of the fitted homographies against the labelled landmarks.

    kps: (N, K, 3) predicted [x, y, score] in source-image pixels, aligned with `samples`.
    """
    thr, ransac_px, mode = eval_cfg["keypoint_threshold"], eval_cfg["ransac_px"], eval_cfg["mode"]
    if mode not in ("per_item", "per_frame"):
        raise ValueError("eval.mode must be 'per_item' or 'per_frame'")
    by_item: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_item[s.item_id].append(i)
    homographies: dict[int, np.ndarray | None] = {}
    if mode == "per_frame":
        for i in range(len(samples)):
            homographies[i] = homography_from_keypoints(kps[i], thr, ransac_px)
    else:
        for idxs in by_item.values():
            pooled = np.zeros((kps.shape[1], 3))
            for k in range(kps.shape[1]):
                good = kps[idxs, k][kps[idxs, k, 2] >= thr]
                if len(good):
                    pooled[k] = (np.median(good[:, 0]), np.median(good[:, 1]), np.median(good[:, 2]))
            h = homography_from_keypoints(pooled, thr, ransac_px)
            for i in idxs:
                homographies[i] = h
    errors: list[float] = []
    raw_errors: list[float] = []
    failed_frames = failed_points = 0
    per_item: dict[str, dict] = {}
    for item_id, idxs in by_item.items():
        item_errors: list[float] = []
        item_failed = 0
        for i in idxs:
            gt = np.asarray(samples[i].keypoints, dtype=np.float64)
            labelled = gt[:, 2] > 0
            if not labelled.any():
                continue
            found = labelled & (kps[i, :, 2] >= thr)
            raw_errors.extend(np.linalg.norm(kps[i, found, :2] - gt[found, :2], axis=1).tolist())
            h = homographies[i]
            if h is None:
                failed_frames += 1
                item_failed += 1
                failed_points += int(labelled.sum())
                continue
            d = np.linalg.norm(court.project(h, court.COURT_POINTS[labelled]) - gt[labelled, :2], axis=1)
            item_errors.extend(d.tolist())
        errors.extend(item_errors)
        per_item[item_id] = {"frames": len(idxs), "failed_frames": item_failed,
                             "mean_px": round(float(np.mean(item_errors)), 3) if item_errors else None}
    n_frames = sum(1 for s in samples if any(v > 0 for _, _, v in s.keypoints))
    total_points = len(errors) + failed_points
    report = {
        "mean_px": round(float(np.mean(errors)), 3) if errors else None,
        "max_px": round(float(np.max(errors)), 3) if errors else None,
        "p95_px": round(float(np.percentile(errors, 95)), 3) if errors else None,
        "keypoint_mean_px": round(float(np.mean(raw_errors)), 3) if raw_errors else None,
        "calibrated_rate": round(1.0 - failed_frames / n_frames, 4) if n_frames else 0.0,
        "score_px": round((float(np.sum(errors)) + FAIL_PENALTY_PX * failed_points) / total_points, 3) if total_points else FAIL_PENALTY_PX,
        "n_frames": n_frames, "failed_frames": failed_frames, "n_points": len(errors), "mode": mode,
        "per_item": per_item,
    }
    return report


@torch.no_grad()
def run_inference(model: nn.Module, loader, device: torch.device, with_loss: bool = False) -> tuple[np.ndarray, float | None]:
    """Predict every sample of a loader. Returns ((N, K, 3) keypoints in source pixels, mean loss)."""
    n = len(loader.dataset)
    out: np.ndarray | None = None
    losses: list[float] = []
    for batch in loader:
        logits = model(batch["image"].to(device))
        if with_loss:
            losses.append(float(imaging.heatmap_loss(logits, batch["target"].to(device))))
        kps = decode_keypoints(logits)
        kps[:, :, :2] *= batch["scale"].numpy()[:, None, :]
        if out is None:
            out = np.zeros((n, kps.shape[1], 3))
        out[batch["index"].numpy()] = kps
    assert out is not None
    return out, (float(np.mean(losses)) if losses else None)


def build_model(model_cfg: dict, pretrained: bool | None = None) -> KeypointNet:
    return KeypointNet(court.NUM_LANDMARKS, model_cfg["backbone"],
                       model_cfg["pretrained"] if pretrained is None else pretrained, model_cfg["decoder_channels"])


def train(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    model_cfg = section(cfg, "model", MODEL_DEFAULTS)
    aug_cfg = section(cfg, "augment", AUGMENT_DEFAULTS)
    eval_cfg = section(cfg, "eval", EVAL_DEFAULTS)
    settings = TrainSettings.from_dict(section(cfg, "train", {**TRAIN_DEFAULTS, **TRAIN_OVERRIDES}))
    seed_everything(settings.seed)
    hw = (int(model_cfg["input_size"][0]), int(model_cfg["input_size"][1]))
    train_samples = load_split(ctx.data_dir, ctx.split_file, CourtSample, "train", "train")
    val_samples = load_split(ctx.data_dir, ctx.split_file, CourtSample, "val", "train")
    if not train_samples or not val_samples:
        raise ValueError(f"need train and val samples; got {len(train_samples)} train, {len(val_samples)} val")
    train_ds = CourtDataset(ctx.data_dir, train_samples, hw, model_cfg["sigma"], aug_cfg)
    val_ds = CourtDataset(ctx.data_dir, val_samples, hw, model_cfg["sigma"], None)
    train_loader = make_loader(train_ds, settings.batch_size, shuffle=True, workers=settings.workers, seed=settings.seed,
                               drop_last=len(train_ds) > settings.batch_size)
    val_loader = make_loader(val_ds, settings.batch_size, shuffle=False, workers=settings.workers, seed=settings.seed)
    model = build_model(model_cfg, pretrained=False if model_cfg["init"] else None)
    if model_cfg["init"]:
        model.load_state_dict(load_checkpoint(Path(model_cfg["init"]))["model"])

    def validate(m: nn.Module) -> dict:
        kps, loss = run_inference(m, val_loader, ctx.device, with_loss=True)
        return {**score_predictions(val_samples, kps, eval_cfg), "loss": loss}

    meta = {"component": "court_calibration", "model": model_cfg, "eval": eval_cfg, "landmarks": court.LANDMARK_NAMES,
            "lineage": ctx.lineage}
    trainer = Trainer(model, settings, ctx.out_dir, ctx.device, ctx.logger, backbone_prefixes=("backbone.",))
    result = trainer.fit(train_loader, _step, validate, meta=meta, resume=ctx.resume)
    return {**result, "train_samples": len(train_samples), "val_samples": len(val_samples)}


def load_model(checkpoint: Path, device: torch.device) -> tuple[KeypointNet, dict]:
    ckpt = load_checkpoint(checkpoint)
    meta = ckpt["meta"]
    model = build_model(meta["model"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


def evaluate(ctx: RunContext, checkpoint: Path, split: str, purpose: str = "report") -> dict:
    model, meta = load_model(checkpoint, ctx.device)
    samples = load_split(ctx.data_dir, ctx.split_file, CourtSample, split, purpose)  # type: ignore[arg-type]
    if not samples:
        raise ValueError(f"no samples in split {split!r}")
    model_cfg = meta["model"]
    hw = (int(model_cfg["input_size"][0]), int(model_cfg["input_size"][1]))
    loader = make_loader(CourtDataset(ctx.data_dir, samples, hw, model_cfg["sigma"], None), 4, shuffle=False, workers=0, seed=0)
    kps, _ = run_inference(model, loader, ctx.device)
    report = score_predictions(samples, kps, meta["eval"])
    report.update({"split": split, "n_samples": len(samples), "checkpoint": str(checkpoint)})
    return report
