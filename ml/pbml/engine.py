"""Shared training loop for the PyTorch components.

One loop for every neural model so the things that are easy to get wrong are written once:
seeding, warm-up + cosine schedule, mixed precision, gradient accumulation and clipping,
an exponential moving average of the weights (the copy that is evaluated and saved),
early stopping on a validation metric, and checkpoints that can be resumed.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from torch import nn

from .runlog import RunLogger

StepFn = Callable[[nn.Module, Any, torch.device], tuple[torch.Tensor, dict[str, float]]]
EvalFn = Callable[[nn.Module], dict[str, Any]]


@dataclass
class TrainSettings:
    epochs: int = 50
    batch_size: int = 8
    lr: float = 1e-3
    backbone_lr_mult: float = 1.0   # learning-rate multiplier for pretrained backbone parameters
    weight_decay: float = 1e-4
    warmup_steps: int = 200
    min_lr_ratio: float = 0.01
    grad_clip: float = 1.0          # 0 disables clipping
    accumulate: int = 1             # optimiser step every N batches (effective batch = batch_size * N)
    amp: bool = True                # mixed precision on CUDA
    ema_decay: float = 0.999        # 0 disables the weight average
    eval_every: int = 1             # epochs between validations
    patience: int = 10              # validations without improvement before stopping; 0 disables
    monitor: str = "loss"           # validation metric to select the best checkpoint on (dotted path)
    mode: str = "min"               # "max" or "min"
    seed: int = 0
    workers: int = 2

    @classmethod
    def from_dict(cls, d: dict) -> "TrainSettings":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"unknown train setting(s): {unknown}; allowed: {sorted(names)}")
        kinds = {f.name: type(f.default) for f in fields(cls)}
        clean = {}
        for k, v in d.items():
            want = kinds[k]
            if isinstance(v, bool) != (want is bool) or isinstance(v, (dict, list)) or v is None:
                raise ValueError(f"train.{k} must be a {want.__name__}, got {v!r}")
            try:
                clean[k] = want(v)
            except (TypeError, ValueError) as e:
                raise ValueError(f"train.{k} must be a {want.__name__}, got {v!r}") from e
            if want is int and float(v) != clean[k]:
                raise ValueError(f"train.{k} must be a whole number, got {v!r}")
        s = cls(**clean)
        if s.mode not in ("max", "min"):
            raise ValueError("train.mode must be 'max' or 'min'")
        if s.epochs < 1 or s.batch_size < 1 or s.accumulate < 1 or s.eval_every < 1:
            raise ValueError("epochs, batch_size, accumulate and eval_every must be >= 1")
        if not 0.0 <= s.ema_decay < 1.0:
            raise ValueError("train.ema_decay must be in [0, 1)")
        return s


TRAIN_DEFAULTS = {f.name: f.default for f in fields(TrainSettings)}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: give every worker its own, reproducible NumPy / random stream."""
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu or install a CUDA build of torch")
    return dev


def make_loader(dataset, batch_size: int, *, shuffle: bool, workers: int, seed: int, collate_fn=None,
                sampler=None, drop_last: bool = False) -> torch.utils.data.DataLoader:
    gen = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
        num_workers=workers, collate_fn=collate_fn, drop_last=drop_last, generator=gen,
        worker_init_fn=seed_worker if workers > 0 else None, persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def plain(obj: Any) -> Any:
    """Nested metrics as plain Python types (NumPy scalars become floats), safe to save and reload."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def lookup(metrics: dict, dotted: str) -> Any:
    cur: Any = metrics
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def split_decay_groups(model: nn.Module, lr: float, weight_decay: float, backbone_lr_mult: float = 1.0,
                       backbone_prefixes: Iterable[str] = ()) -> list[dict]:
    """AdamW parameter groups: no weight decay on biases and normalisation weights, and a
    separate learning rate for parameters whose name starts with a backbone prefix."""
    prefixes = tuple(backbone_prefixes)
    groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim <= 1
        is_backbone = bool(prefixes) and name.startswith(prefixes)
        groups.setdefault((is_backbone, no_decay), []).append(p)
    out = []
    for (is_backbone, no_decay), params in groups.items():
        out.append({"params": params, "lr": lr * (backbone_lr_mult if is_backbone else 1.0),
                    "weight_decay": 0.0 if no_decay else weight_decay})
    if not out:
        raise ValueError("model has no trainable parameters")
    return out


class ModelEma:
    """Exponential moving average of a model's weights; buffers (e.g. BatchNorm statistics) are copied."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.updates = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))  # ramp up so early steps are not frozen in
        ema_params = dict(self.model.named_parameters())
        for name, p in model.named_parameters():
            ema_params[name].mul_(d).add_(p.detach(), alpha=1.0 - d)
        ema_buffers = dict(self.model.named_buffers())
        for name, b in model.named_buffers():
            ema_buffers[name].copy_(b)


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> None:
    """Weights plus plain-Python metadata, so the file loads with torch.load(weights_only=True)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "meta": meta}, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict:
    return torch.load(Path(path), map_location=map_location, weights_only=True)


def update_checkpoint_meta(path: Path, extra: dict) -> dict:
    """Add entries (tuned thresholds, calibrators) to a saved checkpoint's metadata."""
    ckpt = load_checkpoint(path)
    ckpt["meta"] = plain({**ckpt["meta"], **extra})
    tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)
    return ckpt["meta"]


class Trainer:
    def __init__(self, model: nn.Module, settings: TrainSettings, out_dir: Path, device: torch.device,
                 logger: RunLogger | None = None, backbone_prefixes: Iterable[str] = ()):
        self.model = model.to(device)
        self.s = settings
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.logger = logger
        self.amp = bool(settings.amp and device.type == "cuda")
        self.optimizer = torch.optim.AdamW(
            split_decay_groups(self.model, settings.lr, settings.weight_decay, settings.backbone_lr_mult, backbone_prefixes))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.ema = ModelEma(self.model, settings.ema_decay) if settings.ema_decay > 0 else None
        self.scheduler: torch.optim.lr_scheduler.LambdaLR | None = None
        self.epoch = 0
        self.global_step = 0
        self.best: float | None = None
        self.best_metrics: dict[str, Any] = {}
        self.best_epoch = 0
        self.bad_validations = 0

    # -- helpers --
    @property
    def eval_model(self) -> nn.Module:
        return self.ema.model if self.ema is not None else self.model

    def _make_scheduler(self, total_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
        # On a small dataset the configured warm-up could swallow the whole run; cap it at a quarter of the steps.
        warmup, floor = min(self.s.warmup_steps, max(1, total_steps // 4)), self.s.min_lr_ratio
        if warmup < self.s.warmup_steps:
            print(f"note: warm-up shortened from {self.s.warmup_steps} to {warmup} steps (the run has {total_steps} optimiser steps)")

        def factor(step: int) -> float:
            if warmup > 0 and step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value > self.best if self.s.mode == "max" else value < self.best

    def _state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "ema": self.ema.model.state_dict() if self.ema else None,
            "ema_updates": self.ema.updates if self.ema else 0,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch, "global_step": self.global_step, "best": self.best,
            "best_metrics": self.best_metrics, "best_epoch": self.best_epoch,
            "bad_validations": self.bad_validations,
        }

    def _save_last(self) -> None:
        path = self.out_dir / "last.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(self._state(), tmp)
        tmp.replace(path)

    def _resume(self, path: Path) -> None:
        st = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(st["model"])
        if self.ema is not None and st.get("ema") is not None:
            self.ema.model.load_state_dict(st["ema"])
            self.ema.updates = int(st.get("ema_updates", 0))
        self.optimizer.load_state_dict(st["optimizer"])
        if self.scheduler is not None and st.get("scheduler") is not None:
            self.scheduler.load_state_dict(st["scheduler"])
        self.scaler.load_state_dict(st["scaler"])
        self.epoch, self.global_step = int(st["epoch"]), int(st["global_step"])
        self.best, self.best_metrics = st["best"], st.get("best_metrics") or {}
        self.best_epoch = int(st.get("best_epoch", 0))
        self.bad_validations = int(st.get("bad_validations", 0))

    # -- main loop --
    def fit(self, train_loader, step_fn: StepFn, eval_fn: EvalFn, meta: dict | None = None,
            resume: bool = False) -> dict[str, Any]:
        """Train, validating every `eval_every` epochs. Writes best.pt (weights + meta) and last.pt
        (full state for --resume). Returns {"best": value, "metrics": validation report, "epoch": n}."""
        s = self.s
        n_batches = len(train_loader)
        if n_batches == 0:
            raise ValueError("the training loader is empty (no training samples, or batch_size larger than the dataset with drop_last)")
        steps_per_epoch = math.ceil(n_batches / s.accumulate)
        self.scheduler = self._make_scheduler(steps_per_epoch * s.epochs)
        last = self.out_dir / "last.pt"
        if resume:
            if not last.exists():
                raise FileNotFoundError(f"--resume given but {last} does not exist")
            self._resume(last)
        stop = False
        while self.epoch < s.epochs and not stop:
            self.model.train()
            t0, running, logs_sum, seen = time.time(), 0.0, {}, 0
            self.optimizer.zero_grad(set_to_none=True)
            for i, batch in enumerate(train_loader):
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                    loss, logs = step_fn(self.model, batch, self.device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"loss became {loss.item()} at epoch {self.epoch + 1}, batch {i}; "
                        "lower train.lr, or set train.amp=false, and check the labels of this batch")
                self.scaler.scale(loss / s.accumulate).backward()
                if (i + 1) % s.accumulate == 0 or i + 1 == n_batches:
                    if s.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), s.grad_clip)
                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.scaler.get_scale() >= scale_before:  # the optimiser step was not skipped
                        self.scheduler.step()
                    if self.ema is not None:
                        self.ema.update(self.model)
                    self.global_step += 1
                running += float(loss.detach())
                for k, v in logs.items():
                    logs_sum[k] = logs_sum.get(k, 0.0) + float(v)
                seen += 1
            self.epoch += 1
            train_log = {"train/loss": running / seen, "train/lr": self.optimizer.param_groups[0]["lr"],
                         "train/epoch_seconds": time.time() - t0}
            train_log.update({f"train/{k}": v / seen for k, v in logs_sum.items()})
            line = f"epoch {self.epoch:>3}/{s.epochs}  loss {train_log['train/loss']:.4f}"
            if self.epoch % s.eval_every == 0 or self.epoch == s.epochs:
                self.eval_model.eval()
                with torch.no_grad():
                    metrics = plain(eval_fn(self.eval_model))
                value = lookup(metrics, s.monitor)
                if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise KeyError(f"train.monitor={s.monitor!r} is not a number in the validation report: {sorted(metrics)}")
                value = float(value)
                if self.logger:
                    self.logger.log_metrics(metrics, step=self.epoch, prefix="val/")
                line += f"  val {s.monitor} {value:.4f}"
                if math.isfinite(value) and self._improved(value):
                    self.best, self.best_metrics, self.bad_validations, self.best_epoch = value, metrics, 0, self.epoch
                    save_checkpoint(self.out_dir / "best.pt", self.eval_model,
                                    plain({**(meta or {}), "epoch": self.epoch, "monitor": s.monitor, "best": value}))
                    line += "  *"
                else:
                    self.bad_validations += 1
                    if s.patience > 0 and self.bad_validations >= s.patience:
                        stop = True
                        line += "  (early stop)"
            if self.logger:
                self.logger.log_metrics(train_log, step=self.epoch)
            print(line, flush=True)
            self._save_last()
        if self.best is None:
            raise RuntimeError("training finished without a finite validation metric; no checkpoint was saved")
        return {"best": self.best, "metrics": self.best_metrics, "epoch": self.best_epoch,
                "checkpoint": str(self.out_dir / "best.pt")}
