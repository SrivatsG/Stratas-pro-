"""Player detection: fine-tune a pretrained RT-DETR (Apache-2.0) to box the players on court.

Model      RT-DETRv2 from the Hugging Face hub, COCO-pretrained. The COCO head is kept and
           players are trained as its "person" class, so the pretrained person detector is the
           starting point and spectators / officials (unlabelled) become negatives.
Baseline   `pbml evaluate --component player_detection --checkpoint pretrained` scores the
           untouched COCO model, which is the number to beat before fine-tuning is worth it.
Metrics    precision / recall / F1 at IoU 0.5 and the score threshold that maximises F1 on the
           validation split (stored with the checkpoint, never tuned on test or gold), plus AP50.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import imaging, metrics
from ..datasets import DetectionSample, load_split
from ..engine import (TRAIN_DEFAULTS, Trainer, TrainSettings, load_checkpoint, make_loader, save_checkpoint,
                      seed_everything, update_checkpoint_meta)
from ..runlog import section
from . import RunContext

MODEL_DEFAULTS = {"checkpoint": "PekingU/rtdetr_v2_r18vd", "input_size": 640, "person_label": "person",
                  "hf_config": None, "preprocessing": None}  # the last two are for offline tests: build from a config dict
AUGMENT_DEFAULTS = {"scale": [0.75, 1.25], "translate": 0.1, "hflip": 0.5, "brightness": 0.25, "contrast": 0.25, "saturation": 0.25}
EVAL_DEFAULTS = {"iou": 0.5, "min_score": 0.05, "score_threshold": None}
TRAIN_OVERRIDES = {"epochs": 40, "batch_size": 4, "accumulate": 4, "lr": 1e-4, "backbone_lr_mult": 0.1, "warmup_steps": 300,
                   "grad_clip": 0.1, "ema_decay": 0.999, "monitor": "ap50", "mode": "max", "patience": 10}
THRESHOLD_GRID = [round(0.1 + 0.05 * i, 2) for i in range(17)]  # 0.10 .. 0.90
PRETRAINED = "pretrained"


def _hf():
    import transformers
    transformers.logging.set_verbosity_error()
    return transformers


def build_model(model_cfg: dict, load_weights: bool = True) -> tuple[nn.Module, dict]:
    """Returns (model, preprocessing) where preprocessing = {size, normalise, mean, std, class_index, hf_config}."""
    tf = _hf()
    size = int(model_cfg["input_size"])
    if size % 32:
        raise ValueError("model.input_size must be a multiple of 32")
    prep = {"size": size, "normalise": False, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    if model_cfg.get("hf_config"):
        hf_cfg = dict(model_cfg["hf_config"])
        config = tf.AutoConfig.for_model(hf_cfg.pop("model_type"), **hf_cfg)
        model = tf.AutoModelForObjectDetection.from_config(config)
        if model_cfg.get("preprocessing"):
            prep.update({k: model_cfg["preprocessing"][k] for k in ("normalise", "mean", "std")})
    else:
        name = model_cfg["checkpoint"]
        if load_weights:
            model = tf.AutoModelForObjectDetection.from_pretrained(name)
        else:
            model = tf.AutoModelForObjectDetection.from_config(tf.AutoConfig.from_pretrained(name))
        try:
            proc = tf.AutoImageProcessor.from_pretrained(name)
            prep["normalise"] = bool(getattr(proc, "do_normalize", False))
            if prep["normalise"]:
                prep["mean"], prep["std"] = [float(v) for v in proc.image_mean], [float(v) for v in proc.image_std]
        except Exception as e:  # noqa: BLE001 - a missing processor config must not block training
            print(f"note: could not read the image processor of {name} ({e}); using 0..1 pixel scaling")
    wanted = str(model_cfg["person_label"]).lower()
    ids = [int(i) for i, label in model.config.id2label.items() if str(label).lower() == wanted]
    if len(ids) != 1:
        raise ValueError(f"the checkpoint has no single class named {wanted!r}; set model.person_label to one of its classes")
    prep["class_index"] = ids[0]
    prep["hf_config"] = json.loads(model.config.to_json_string())
    return model, prep


def to_input(warped: np.ndarray, prep: dict) -> torch.Tensor:
    """RGB uint8 image already at model size -> model input tensor."""
    x = warped.astype(np.float32) / 255.0
    if prep["normalise"]:
        x = (x - np.asarray(prep["mean"], dtype=np.float32)) / np.asarray(prep["std"], dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def preprocess(img: np.ndarray, prep: dict) -> torch.Tensor:
    """RGB uint8 source frame -> model input tensor (plain resize to size x size)."""
    size = prep["size"]
    return to_input(imaging.warp_image(img, imaging.resize_matrix((img.shape[1], img.shape[0]), (size, size)), (size, size)), prep)


class DetectionDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, samples: list[DetectionSample], prep: dict, augment: dict | None):
        self.root, self.samples, self.prep, self.augment = Path(root), samples, prep, augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        img = imaging.read_rgb(self.root / s.image)
        h, w = img.shape[:2]
        size = self.prep["size"]
        m = imaging.resize_matrix((w, h), (size, size))
        if self.augment:
            rng = imaging.worker_rng()
            a, _ = imaging.random_affine(rng, (size, size), scale=tuple(self.augment["scale"]),
                                         translate=self.augment["translate"], hflip=self.augment["hflip"])
            m = a @ m
        img = imaging.warp_image(img, m, (size, size))
        if self.augment:
            img = imaging.photometric(rng, img, self.augment["brightness"], self.augment["contrast"], self.augment["saturation"])
        boxes, keep = imaging.warp_boxes(np.asarray(s.boxes, dtype=np.float64).reshape(-1, 4), m, (size, size))
        boxes = boxes[keep]
        cxcywh = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
                           boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1) / size
        return {"image": to_input(img, self.prep), "boxes": torch.from_numpy(cxcywh.astype(np.float32)).reshape(-1, 4),
                "index": i, "size": (w, h)}


def collate(batch: list[dict]) -> dict:
    return {"image": torch.stack([b["image"] for b in batch]), "boxes": [b["boxes"] for b in batch],
            "index": [b["index"] for b in batch], "size": [b["size"] for b in batch]}


def make_step(class_index: int):
    def step(model: nn.Module, batch: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
        labels = [{"class_labels": torch.full((len(b),), class_index, dtype=torch.long, device=device), "boxes": b.to(device)}
                  for b in batch["boxes"]]
        out = model(pixel_values=batch["image"].to(device, non_blocking=True), labels=labels)
        return out.loss, {}
    return step


@torch.no_grad()
def detect_batch(model: nn.Module, images: torch.Tensor, sizes: list[tuple[int, int]], class_index: int,
                 device: torch.device, min_score: float = 0.05) -> list[list[tuple[tuple[float, float, float, float], float]]]:
    """Model input batch -> per image, [(xyxy box in source pixels, score)] for the player class."""
    out = model(pixel_values=images.to(device))
    scores = torch.sigmoid(out.logits.float()[..., class_index]).cpu().numpy()
    boxes = out.pred_boxes.float().cpu().numpy()
    results = []
    for b, (w, h) in enumerate(sizes):
        rows = []
        for q in np.flatnonzero(scores[b] >= min_score):
            cx, cy, bw, bh = boxes[b, q]
            x1, y1 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
            x2, y2 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
            if x2 - x1 > 1 and y2 - y1 > 1:
                rows.append(((float(x1), float(y1), float(x2), float(y2)), float(scores[b, q])))
        results.append(rows)
    return results


def detect_images(model: nn.Module, prep: dict, images: list[np.ndarray], device: torch.device, min_score: float = 0.05,
                  batch_size: int = 4) -> list[list[tuple[tuple[float, float, float, float], float]]]:
    """Detect players in a list of RGB frames (used by tracking and by the inference pipeline)."""
    out: list = []
    for i in range(0, len(images), batch_size):
        chunk = images[i:i + batch_size]
        x = torch.stack([preprocess(img, prep) for img in chunk])
        out.extend(detect_batch(model, x, [(img.shape[1], img.shape[0]) for img in chunk], prep["class_index"], device, min_score))
    return out


def score_detections(samples: list[DetectionSample], preds: list[list], eval_cfg: dict, score_threshold: float | None) -> dict:
    """Precision / recall / F1 at one score threshold (tuned here when not given) and AP50."""
    gt = {i: [tuple(b) for b in s.boxes] for i, s in enumerate(samples)}
    pred = {i: rows for i, rows in enumerate(preds)}
    iou_thr = eval_cfg["iou"]
    tuned = score_threshold is None
    if tuned:
        sweep = [metrics.detection_scores(gt, pred, iou_thr, t) for t in THRESHOLD_GRID]
        k = metrics.plateau_argmax([r["f1"] for r in sweep])
        best, score_threshold = sweep[k], THRESHOLD_GRID[k]
    else:
        best = metrics.detection_scores(gt, pred, iou_thr, score_threshold)
    return {**best, "ap50": metrics.average_precision(gt, pred, iou_thr), "score_threshold": score_threshold,
            "threshold_tuned_here": tuned, "n_images": len(samples), "n_boxes": sum(len(v) for v in gt.values())}


@torch.no_grad()
def run_inference(model: nn.Module, loader, class_index: int, device: torch.device, min_score: float) -> list[list]:
    preds: list = [None] * len(loader.dataset)
    for batch in loader:
        for i, rows in zip(batch["index"], detect_batch(model, batch["image"], batch["size"], class_index, device, min_score)):
            preds[i] = rows
    return preds


def train(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    model_cfg = section(cfg, "model", MODEL_DEFAULTS)
    aug_cfg = section(cfg, "augment", AUGMENT_DEFAULTS)
    eval_cfg = section(cfg, "eval", EVAL_DEFAULTS)
    settings = TrainSettings.from_dict(section(cfg, "train", {**TRAIN_DEFAULTS, **TRAIN_OVERRIDES}))
    seed_everything(settings.seed)
    train_samples = load_split(ctx.data_dir, ctx.split_file, DetectionSample, "train", "train")
    val_samples = load_split(ctx.data_dir, ctx.split_file, DetectionSample, "val", "train")
    if not train_samples or not val_samples:
        raise ValueError(f"need train and val samples; got {len(train_samples)} train, {len(val_samples)} val")
    model, prep = build_model(model_cfg)
    train_ds = DetectionDataset(ctx.data_dir, train_samples, prep, aug_cfg)
    val_ds = DetectionDataset(ctx.data_dir, val_samples, prep, None)
    train_loader = make_loader(train_ds, settings.batch_size, shuffle=True, workers=settings.workers, seed=settings.seed,
                               collate_fn=collate, drop_last=len(train_ds) > settings.batch_size)
    val_loader = make_loader(val_ds, settings.batch_size, shuffle=False, workers=settings.workers, seed=settings.seed, collate_fn=collate)

    def validate(m: nn.Module) -> dict:
        preds = run_inference(m, val_loader, prep["class_index"], ctx.device, eval_cfg["min_score"])
        return score_detections(val_samples, preds, eval_cfg, eval_cfg["score_threshold"])

    meta = {"component": "player_detection", "model": {k: v for k, v in model_cfg.items() if k not in ("hf_config", "preprocessing")},
            "preprocessing": prep, "eval": eval_cfg, "lineage": ctx.lineage}
    trainer = Trainer(model, settings, ctx.out_dir, ctx.device, ctx.logger, backbone_prefixes=("model.backbone.",))
    result = trainer.fit(train_loader, make_step(prep["class_index"]), validate, meta=meta, resume=ctx.resume)
    update_checkpoint_meta(Path(result["checkpoint"]), {"score_threshold": result["metrics"]["score_threshold"]})
    return {**result, "train_samples": len(train_samples), "val_samples": len(val_samples)}


def export_pretrained(ctx: RunContext) -> Path:
    """Save the untouched pretrained detector as a checkpoint, so the baseline can be scored like any model."""
    model_cfg = section(ctx.cfg, "model", MODEL_DEFAULTS)
    eval_cfg = section(ctx.cfg, "eval", EVAL_DEFAULTS)
    model, prep = build_model(model_cfg)
    path = Path(ctx.out_dir) / "pretrained.pt"
    save_checkpoint(path, model, {"component": "player_detection", "model": {k: v for k, v in model_cfg.items() if k not in ("hf_config", "preprocessing")},
                                  "preprocessing": prep, "eval": eval_cfg, "score_threshold": None, "lineage": ctx.lineage,
                                  "pretrained_baseline": True})
    return path


def load_model(checkpoint: Path, device: torch.device) -> tuple[nn.Module, dict]:
    tf = _hf()
    ckpt = load_checkpoint(checkpoint)
    meta = ckpt["meta"]
    hf_cfg = dict(meta["preprocessing"]["hf_config"])
    config = tf.AutoConfig.for_model(hf_cfg.pop("model_type"), **hf_cfg)
    model = tf.AutoModelForObjectDetection.from_config(config)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), meta


def evaluate(ctx: RunContext, checkpoint: Path | str, split: str, purpose: str = "report") -> dict:
    """Score a checkpoint on a split. The score threshold comes from the checkpoint (tuned on val);
    a baseline without one has it tuned on val first, never on the split being scored."""
    if str(checkpoint) == PRETRAINED:
        checkpoint = export_pretrained(ctx)
    model, meta = load_model(Path(checkpoint), ctx.device)
    prep, eval_cfg = meta["preprocessing"], meta["eval"]

    def predict(split_name: str, split_purpose: str) -> tuple[list[DetectionSample], list]:
        samples = load_split(ctx.data_dir, ctx.split_file, DetectionSample, split_name, split_purpose)  # type: ignore[arg-type]
        if not samples:
            raise ValueError(f"no samples in split {split_name!r}")
        loader = make_loader(DetectionDataset(ctx.data_dir, samples, prep, None), 4, shuffle=False, workers=0, seed=0, collate_fn=collate)
        return samples, run_inference(model, loader, prep["class_index"], ctx.device, eval_cfg["min_score"])

    threshold = meta.get("score_threshold") or eval_cfg.get("score_threshold")
    threshold_source = "checkpoint"
    if threshold is None:
        val_samples, val_preds = predict("val", "report")
        threshold = score_detections(val_samples, val_preds, eval_cfg, None)["score_threshold"]
        threshold_source = "tuned on val"
    samples, preds = predict(split, purpose)
    report = score_detections(samples, preds, eval_cfg, threshold)
    report.update({"split": split, "checkpoint": str(checkpoint), "threshold_source": threshold_source})
    return report
