"""Image I/O, label-aware augmentation and heatmap helpers shared by the vision components.

Coordinates are continuous pixels: (0, 0) is the top-left corner of the image and the centre
of pixel (i, j) is (j + 0.5, i + 0.5). Every function here keeps that convention, so a label
warped with the same matrix as its image stays on the same spot to sub-pixel accuracy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = (114, 114, 114)


def read_rgb(path: Path) -> np.ndarray:
    """Read an image as RGB uint8 (H, W, 3). Works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_tensor(img: np.ndarray, normalise: bool) -> torch.Tensor:
    """uint8 RGB (H, W, 3) -> float32 CHW in 0..1, optionally ImageNet-normalised."""
    x = img.astype(np.float32) / 255.0
    if normalise:
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


# ---------- geometry ----------

def resize_matrix(src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    """3x3 matrix for a plain resize (aspect ratio not preserved)."""
    (w, h), (ow, oh) = src_wh, dst_wh
    return np.array([[ow / w, 0, 0], [0, oh / h, 0], [0, 0, 1]], dtype=np.float64)


def random_affine(rng: np.random.Generator, dst_wh: tuple[int, int], *, scale: tuple[float, float] = (1.0, 1.0),
                  translate: float = 0.0, hflip: float = 0.0) -> tuple[np.ndarray, bool]:
    """Random scale about the centre, translation (fraction of the size) and mirror, in output space.

    Returns the 3x3 matrix and whether the image was mirrored.
    """
    w, h = dst_wh
    s = rng.uniform(scale[0], scale[1])
    tx = rng.uniform(-translate, translate) * w
    ty = rng.uniform(-translate, translate) * h
    m = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty], [0, 0, 1]], dtype=np.float64)
    flipped = bool(rng.random() < hflip)
    if flipped:
        m = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ m
    return m, flipped


def warp_image(img: np.ndarray, m: np.ndarray, dst_wh: tuple[int, int]) -> np.ndarray:
    """Apply a 3x3 affine matrix given in continuous coordinates."""
    a, b = m[:2, :2], m[:2, 2]
    # continuous x' = A x + b  ->  pixel-index x'_i = A (x_i + 0.5) + b - 0.5
    idx = np.concatenate([a, (a @ np.array([0.5, 0.5]) + b - 0.5).reshape(2, 1)], axis=1)
    return cv2.warpAffine(img, idx, dst_wh, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=PAD_VALUE)


def warp_points(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return pts @ m[:2, :2].T + m[:2, 2]


def warp_boxes(boxes: np.ndarray, m: np.ndarray, dst_wh: tuple[int, int], min_size: float = 2.0,
               min_visible: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Warp xyxy boxes with an axis-aligned affine and clip them to the output image.

    Returns (boxes, keep): a box is dropped when it shrinks below `min_size` pixels or when
    less than `min_visible` of its area is still inside the image.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes.copy(), np.zeros(0, dtype=bool)
    p1, p2 = warp_points(boxes[:, :2], m), warp_points(boxes[:, 2:], m)
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    area = np.prod(hi - lo, axis=1)
    w, h = dst_wh
    clo = np.clip(lo, 0, [w, h])
    chi = np.clip(hi, 0, [w, h])
    size = chi - clo
    keep = (size[:, 0] >= min_size) & (size[:, 1] >= min_size) & (np.prod(size, axis=1) >= min_visible * np.maximum(area, 1e-9))
    return np.concatenate([clo, chi], axis=1), keep


def photometric(rng: np.random.Generator, img: np.ndarray, brightness: float = 0.2, contrast: float = 0.2,
                saturation: float = 0.2) -> np.ndarray:
    """Random brightness / contrast / saturation jitter on an RGB uint8 image."""
    params = draw_photometric(rng, brightness, contrast, saturation)
    return apply_photometric(img, params)


def draw_photometric(rng: np.random.Generator, brightness: float = 0.2, contrast: float = 0.2,
                     saturation: float = 0.2) -> tuple[float, float, float]:
    return (1.0 + rng.uniform(-brightness, brightness), 1.0 + rng.uniform(-contrast, contrast),
            1.0 + rng.uniform(-saturation, saturation))


def apply_photometric(img: np.ndarray, params: tuple[float, float, float]) -> np.ndarray:
    """Apply jitter drawn by `draw_photometric`; the same parameters give the same change on every frame."""
    b, c, s = params
    x = img.astype(np.float32) * b
    x = (x - 127.5) * c + 127.5  # fixed pivot, so a stack of frames gets exactly the same change
    grey = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    x = grey[..., None] + (x - grey[..., None]) * s
    return np.clip(x, 0, 255).astype(np.uint8)


# ---------- heatmaps ----------

def render_gaussian(heatmap: np.ndarray, x: float, y: float, sigma: float) -> None:
    """Draw a unit-peak Gaussian centred on the continuous point (x, y), in heatmap pixels, in place."""
    h, w = heatmap.shape
    r = max(1, int(np.ceil(3 * sigma)))
    cx, cy = x - 0.5, y - 0.5  # pixel-index position of the point
    x0, x1 = max(0, int(np.floor(cx)) - r), min(w, int(np.floor(cx)) + r + 2)
    y0, y1 = max(0, int(np.floor(cy)) - r), min(h, int(np.floor(cy)) + r + 2)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    g = np.exp(-((xs[None, :] - cx) ** 2 + (ys[:, None] - cy) ** 2) / (2 * sigma * sigma))
    np.maximum(heatmap[y0:y1, x0:x1], g, out=heatmap[y0:y1, x0:x1])


def heatmap_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None,
                 beta: float = 2.0) -> torch.Tensor:
    """Soft-target focal loss for Gaussian heatmaps (the "quality focal loss" of Li et al. 2020).

    Each pixel pays binary cross-entropy against its soft target, scaled by |target - p|^beta.
    The scaling silences the huge number of easy background pixels, and the loss is minimised
    exactly when the prediction equals the target, so peaks keep their sub-pixel position.

    Works on any shape (2-D maps, 1-D timelines). `mask` is 1 where the target is known.
    Normalised by the target mass, so the value does not depend on the map size.
    """
    logits, target = logits.float(), target.float()
    p = torch.sigmoid(logits)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * (target - p).abs().pow(beta)
    if mask is not None:
        mask = mask.float().expand_as(loss)
        loss, target = loss * mask, target * mask
    return loss.sum() / target.sum().clamp_min(1.0)


def _log_parabola(lo: float, mid: float, hi: float) -> float | None:
    """Sub-pixel offset of a peak from three samples; exact when the peak is Gaussian."""
    if min(lo, mid, hi) <= 1e-6:
        return None
    a, b, c = np.log(lo), np.log(mid), np.log(hi)
    curve = a - 2 * b + c
    if curve >= -1e-9:
        return None
    return float(np.clip(0.5 * (a - c) / curve, -1.0, 1.0))


def decode_peak(prob: np.ndarray, window: int = 2) -> tuple[float, float, float]:
    """Highest peak of a probability map -> (x, y, score), continuous heatmap pixels.

    The maximum is refined to sub-pixel accuracy with a log-parabola fit through its
    neighbours; at the border, or when the peak is too sharp for that, the probability-weighted
    centroid of a (2*window+1)^2 patch is used instead.
    """
    h, w = prob.shape
    iy, ix = np.unravel_index(int(np.argmax(prob)), prob.shape)
    iy, ix = int(iy), int(ix)
    score = float(prob[iy, ix])
    dx = _log_parabola(float(prob[iy, ix - 1]), score, float(prob[iy, ix + 1])) if 0 < ix < w - 1 else None
    dy = _log_parabola(float(prob[iy - 1, ix]), score, float(prob[iy + 1, ix])) if 0 < iy < h - 1 else None
    if dx is not None and dy is not None:
        return ix + 0.5 + dx, iy + 0.5 + dy, score
    y0, y1 = max(0, iy - window), min(h, iy + window + 1)
    x0, x1 = max(0, ix - window), min(w, ix + window + 1)
    patch = prob[y0:y1, x0:x1].astype(np.float64)
    total = patch.sum()
    if total <= 0:
        return ix + 0.5, iy + 0.5, score
    xs = np.arange(x0, x1) + 0.5
    ys = np.arange(y0, y1) + 0.5
    return float((patch.sum(axis=0) * xs).sum() / total), float((patch.sum(axis=1) * ys).sum() / total), score


def worker_rng() -> np.random.Generator:
    """A fresh generator drawn from NumPy's global state, which the trainer seeds per process
    and per DataLoader worker. Use one per sample so workers never repeat each other."""
    return np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))
