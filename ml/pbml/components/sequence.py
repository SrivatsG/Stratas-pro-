"""Shared pieces of the timeline models (rally segmentation and contact spotting):
the temporal network and the dataset of random crops over per-video feature sequences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import features as F_
from ..datasets import SequenceItem, Span

NET_DEFAULTS = {"hidden": 96, "levels": 5, "kernel": 5, "gru_layers": 1, "dropout": 0.1}


class _ResBlock(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel - 1) // 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation), nn.GroupNorm(8, ch), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation), nn.GroupNorm(8, ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.net(x))


class TemporalNet(nn.Module):
    """Dilated residual 1-D convolutions followed by a bidirectional GRU; one linear head per output.

    Input (B, T, D) -> {head name: (B, T, n)}. Sees the whole sequence in both directions,
    which is fine for post-match analysis.
    """

    def __init__(self, in_dim: int, heads: dict[str, int], hidden: int = 96, levels: int = 5, kernel: int = 5,
                 gru_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        if hidden % 8 or kernel % 2 == 0:
            raise ValueError("hidden must be a multiple of 8 and kernel must be odd")
        self.inp = nn.Conv1d(in_dim, hidden, 1)
        self.blocks = nn.ModuleList([_ResBlock(hidden, kernel, 2 ** i, dropout) for i in range(levels)])
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=gru_layers, batch_first=True, bidirectional=True)
        self.heads = nn.ModuleDict({name: nn.Linear(hidden, n) for name, n in heads.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        y = self.inp(x.transpose(1, 2))
        for block in self.blocks:
            y = block(y)
        y, _ = self.gru(y.transpose(1, 2))
        return {name: head(y) for name, head in self.heads.items()}


class LoadedItem:
    """A video's features at the model's frame rate, with its labels turned into per-frame arrays."""

    def __init__(self, root: Path, item: SequenceItem, fps: float):
        self.item = item
        self.mf = F_.MatchFeatures.load(Path(root) / item.features).decimate(fps)
        self.x = F_.timeline_features(self.mf)
        self.t_ms = self.mf.t_ms
        self.known = span_mask(self.t_ms, item.labelled_spans)

    def __len__(self) -> int:
        return len(self.t_ms)


def span_mask(t_ms: np.ndarray, spans: list[Span] | None, margin_ms: int = 0) -> np.ndarray:
    """Per-frame bool: inside any span (all True when spans is None)."""
    if spans is None:
        return np.ones(len(t_ms), dtype=bool)
    mask = np.zeros(len(t_ms), dtype=bool)
    for s in spans:
        mask |= (t_ms >= s.start_ms - margin_ms) & (t_ms < s.end_ms + margin_ms)
    return mask


class CropDataset(torch.utils.data.Dataset):
    """Random fixed-length crops over the videos; `arrays[i]` holds the per-frame targets of video i.

    Crops start at a random frame that has a known label, are padded when a video is shorter
    than the crop, and (when `augment`) get a random player-slot permutation and position noise.
    `permute_target` re-maps targets that depend on slot order.
    """

    def __init__(self, items: list[LoadedItem], arrays: list[dict[str, np.ndarray]], length: int, crops_per_epoch: int,
                 augment: bool, noise: float = 0.01, permute_target=None):
        self.items, self.arrays, self.length, self.n = items, arrays, length, crops_per_epoch
        self.augment, self.noise, self.permute_target = augment, noise, permute_target
        self.starts = [np.flatnonzero(it.known) for it in items]
        weights = np.array([len(s) for s in self.starts], dtype=np.float64)
        if weights.sum() == 0:
            raise ValueError("no labelled frames in the training items")
        self.weights = weights / weights.sum()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, _: int) -> dict:
        rng = np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))
        i = int(rng.choice(len(self.items), p=self.weights))
        it, arr = self.items[i], self.arrays[i]
        anchor = int(rng.choice(self.starts[i]))
        start = int(np.clip(anchor - rng.integers(0, self.length), 0, max(0, len(it) - self.length)))
        end = min(len(it), start + self.length)
        x = it.x[start:end].copy()
        out = {k: v[start:end].copy() for k, v in arr.items()}
        if self.augment:
            perm = F_.SLOT_PERMUTATIONS[int(rng.integers(len(F_.SLOT_PERMUTATIONS)))]
            x = F_.permute_slots(x, perm)
            if self.permute_target is not None:
                out = self.permute_target(out, perm)
            x = x + rng.normal(0, self.noise, size=x.shape).astype(np.float32) * (x != 0)
        pad = self.length - len(x)
        valid = np.ones(self.length, dtype=np.float32)
        if pad > 0:
            valid[len(x):] = 0.0
            x = np.concatenate([x, np.zeros((pad, x.shape[1]), dtype=np.float32)])
            out = {k: np.concatenate([v, np.zeros((pad, *v.shape[1:]), dtype=v.dtype)]) for k, v in out.items()}
        batch = {"x": torch.from_numpy(x.astype(np.float32)), "valid": torch.from_numpy(valid)}
        batch.update({k: torch.from_numpy(v) for k, v in out.items()})
        return batch


@torch.no_grad()
def predict_sequence(model: TemporalNet, x: np.ndarray, device: torch.device, chunk: int = 20000, overlap: int = 512) -> dict[str, np.ndarray]:
    """Run the network over a whole video. Long videos are processed in overlapping chunks and the
    halves of each overlap are taken from the chunk that has more context."""
    t = len(x)
    if t <= chunk:
        out = model(torch.from_numpy(x).unsqueeze(0).to(device))
        return {k: v[0].float().cpu().numpy() for k, v in out.items()}
    result: dict[str, np.ndarray] = {}
    step = chunk - overlap
    for start in range(0, t, step):
        end = min(t, start + chunk)
        out = model(torch.from_numpy(x[start:end]).unsqueeze(0).to(device))
        lo = start if start == 0 else start + overlap // 2
        for k, v in out.items():
            v = v[0].float().cpu().numpy()
            if k not in result:
                result[k] = np.zeros((t, v.shape[1]), dtype=np.float32)
            result[k][lo:end] = v[lo - start:]
        if end == t:
            break
    return result
