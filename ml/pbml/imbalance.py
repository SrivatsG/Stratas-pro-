"""Class-imbalance tools: loss weights, focal loss, balanced sampling and probability calibration.

Re-weighting a loss or re-sampling a dataset makes a model over-predict rare classes, so the
probabilities it outputs no longer match how often each class really occurs. Always fit a
calibrator on the validation split (natural class mix) afterwards; `fit_calibrator` does that.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def class_counts(labels: Sequence[int], num_classes: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.int64)
    for k, v in Counter(int(x) for x in labels).items():
        if not 0 <= k < num_classes:
            raise ValueError(f"label {k} outside 0..{num_classes - 1}")
        counts[k] = v
    return counts


def class_weights(counts: Sequence[int], scheme: str = "inv_sqrt", beta: float = 0.999, max_ratio: float = 20.0) -> np.ndarray:
    """Per-class loss weights, scaled so the average weight over the training examples is 1.

    none       every class weighs 1
    inverse    1 / n                     strongest; unstable for very rare classes
    inv_sqrt   1 / sqrt(n)               the default: lifts rare classes without drowning common ones
    effective  (1 - beta) / (1 - beta^n) "class-balanced loss" (Cui et al. 2019)

    Classes with no examples get weight 0. `max_ratio` caps the largest / smallest weight.
    """
    n = np.asarray(counts, dtype=np.float64)
    if np.any(n < 0):
        raise ValueError("negative class count")
    present = n > 0
    if not present.any():
        raise ValueError("no training examples")
    w = np.zeros_like(n)
    if scheme == "none":
        w[present] = 1.0
    elif scheme == "inverse":
        w[present] = 1.0 / n[present]
    elif scheme == "inv_sqrt":
        w[present] = 1.0 / np.sqrt(n[present])
    elif scheme == "effective":
        if not 0.0 < beta < 1.0:
            raise ValueError("beta must be in (0, 1)")
        w[present] = (1.0 - beta) / (1.0 - np.power(beta, n[present]))
    else:
        raise ValueError(f"unknown weighting scheme {scheme!r}")
    if max_ratio and max_ratio > 0:
        w[present] = np.minimum(w[present], w[present].min() * max_ratio)
    w *= n.sum() / (w * n).sum()  # mean weight over examples == 1, so the loss scale is unchanged
    return w


def sample_weights(labels: Sequence[int], num_classes: int, power: float = 0.5) -> np.ndarray:
    """Per-example sampling weights proportional to 1 / n_class^power (0 = natural, 1 = fully balanced)."""
    counts = class_counts(labels, num_classes).astype(np.float64)
    per_class = np.zeros(num_classes)
    per_class[counts > 0] = 1.0 / np.power(counts[counts > 0], power)
    return per_class[np.asarray(labels, dtype=np.int64)]


def balanced_sampler(labels: Sequence[int], num_classes: int, power: float = 0.5, seed: int = 0) -> torch.utils.data.WeightedRandomSampler:
    weights = torch.as_tensor(sample_weights(labels, num_classes, power), dtype=torch.double)
    gen = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=gen)


def weighted_focal_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None,
                        gamma: float = 0.0, label_smoothing: float = 0.0) -> torch.Tensor:
    """Multi-class cross-entropy with optional class weights, focal term and label smoothing.

    gamma = 0 is plain (weighted) cross-entropy. The result is the weighted mean over the batch,
    the same normalisation as torch.nn.functional.cross_entropy.
    """
    logits = logits.float()
    ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=label_smoothing)
    if gamma > 0:
        pt = F.softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        ce = ce * (1.0 - pt).clamp_min(0.0).pow(gamma)
    if weight is None:
        return ce.mean()
    w = weight.to(logits.device, logits.dtype)[target]
    return (ce * w).sum() / w.sum().clamp_min(1e-12)


def binary_pos_weight(positives: int, negatives: int, cap: float = 50.0) -> float:
    """pos_weight for BCE-with-logits: how much more a positive frame counts than a negative one."""
    if positives <= 0:
        return 1.0
    return float(min(cap, max(1.0, negatives / positives)))


# ---------- calibration ----------

class Calibrator:
    """Maps raw logits to calibrated probabilities: softmax(logits / temperature + bias)."""

    def __init__(self, temperature: float = 1.0, bias: Sequence[float] | None = None):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.bias = None if bias is None else [float(b) for b in bias]

    def probabilities(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64) / self.temperature
        if self.bias is not None:
            z = z + np.asarray(self.bias, dtype=np.float64)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {"temperature": self.temperature, "bias": self.bias}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Calibrator":
        return cls() if not d else cls(d.get("temperature", 1.0), d.get("bias"))


def nll(probabilities: np.ndarray, labels: Sequence[int]) -> float:
    p = np.asarray(probabilities, dtype=np.float64)
    idx = np.asarray(labels, dtype=np.int64)
    return float(-np.log(np.clip(p[np.arange(len(idx)), idx], 1e-12, None)).mean())


def fit_calibrator(logits: np.ndarray, labels: Sequence[int], mode: str = "vector", l2: float = 0.05) -> Calibrator:
    """Fit on validation logits (natural class mix), minimising the unweighted negative log-likelihood.

    temperature   one scalar; fixes over-confidence
    vector        temperature + a bias per class; also undoes the class-prior shift that loss
                  weights and balanced sampling introduce. `l2` keeps the biases small when a
                  class has few validation examples.

    The fitted calibrator is kept only if it does not make validation NLL worse than no calibration.
    """
    if mode not in ("none", "temperature", "vector"):
        raise ValueError(f"unknown calibration mode {mode!r}")
    x = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    if mode == "none" or len(y) == 0:
        return Calibrator()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=(mode == "vector"))
    params = [log_t] + ([bias] if mode == "vector" else [])
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(x / log_t.exp() + bias, y)
        if mode == "vector":
            loss = loss + l2 * bias.pow(2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.detach().exp().clamp(0.05, 20.0))
    fitted = Calibrator(t, bias.detach().tolist() if mode == "vector" else None)
    if not np.isfinite(t) or (fitted.bias and not np.all(np.isfinite(fitted.bias))):
        return Calibrator()
    raw = Calibrator()
    y_np = y.numpy()
    return fitted if nll(fitted.probabilities(x.numpy()), y_np) <= nll(raw.probabilities(x.numpy()), y_np) else raw


def risk_coverage(confidence: Sequence[float], correct: Sequence[bool], thresholds: Sequence[float]) -> list[dict]:
    """Accuracy of the predictions kept at each confidence threshold, and how many are kept."""
    c = np.asarray(confidence, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    rows = []
    for t in thresholds:
        keep = c >= t
        rows.append({"threshold": round(float(t), 4), "coverage": round(float(keep.mean()), 4) if len(c) else 0.0,
                     "accuracy": round(float(ok[keep].mean()), 4) if keep.any() else None})
    return rows
