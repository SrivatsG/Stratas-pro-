"""What each player track looks like: a colour description of the shirt and the shorts.

The tracker breaks one player into many tracks (missed detections, crossings, leaving the frame).
A person names each of the four players once; the API then gives every other track to the player it
looks like, under hard rules (one person is never in two places at once, partners share a side of the
net). This module only describes appearance; the matching lives in `pbapi.identity`.

Descriptor (version `DESCRIPTOR_VERSION`), per region (torso, then shorts), L1-normalised:
  - hue x saturation histogram of the coloured pixels (saturation >= 40), 12 x 4 bins
  - brightness histogram of the grey / white / black pixels (saturation < 40), 6 bins
  - the share of coloured pixels, as one extra bin
So white and beige shirts, which differ mostly in saturation and hue, land in different bins.

It is a hand-made description, not a learned re-identification model: players in near-identical
clothing will not separate, and the matching then leans on the position rules alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DESCRIPTOR_VERSION = "hsv-torso-shorts-0.1"
H_BINS, S_BINS, V_BINS = 12, 4, 6
REGION_LEN = H_BINS * S_BINS + V_BINS + 1
SAT_COLOURED = 40
MIN_BOX_H = 40          # px; smaller boxes carry too few pixels to describe
# Parts of the box (fractions of its height / width) that hold the shirt and the shorts.
TORSO = (0.18, 0.46)
SHORTS = (0.50, 0.66)
SIDE_MARGIN = 0.22


def _region(hsv: np.ndarray) -> np.ndarray:
    pix = hsv.reshape(-1, 3).astype(np.float64)
    if len(pix) == 0:
        return np.zeros(REGION_LEN)
    coloured = pix[:, 1] >= SAT_COLOURED
    hs, _, _ = np.histogram2d(pix[coloured, 0], pix[coloured, 1], bins=[H_BINS, S_BINS], range=[[0, 180], [SAT_COLOURED, 256]])
    v, _ = np.histogram(pix[~coloured, 2], bins=V_BINS, range=(0, 256))
    out = np.concatenate([hs.ravel(), v, [coloured.sum()]])
    return out / max(1.0, len(pix) + coloured.sum())


def describe_box(frame_rgb: np.ndarray, box) -> np.ndarray | None:
    """Descriptor of one person box in an RGB frame, or None when the box is too small or off the frame."""
    import cv2

    h_img, w_img = frame_rgb.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if h < MIN_BOX_H or w < 8:
        return None
    parts = []
    for top, bottom in (TORSO, SHORTS):
        ya, yb = int(max(0, y1 + top * h)), int(min(h_img, y1 + bottom * h))
        xa, xb = int(max(0, x1 + SIDE_MARGIN * w)), int(min(w_img, x2 - SIDE_MARGIN * w))
        if yb - ya < 4 or xb - xa < 4:
            return None
        hsv = cv2.cvtColor(np.ascontiguousarray(frame_rgb[ya:yb, xa:xb]), cv2.COLOR_RGB2HSV)
        parts.append(_region(hsv))
    return np.concatenate(parts)


def describe_clear(frame_rgb: np.ndarray, rows: list[tuple[tuple, float]], min_score: float = 0.5) -> list[tuple[tuple, np.ndarray]]:
    """[(box, description)] for the confident boxes of a frame that no other person overlaps (a shared crop mixes two people)."""
    sure = [b for b, s in rows if s >= min_score]
    others = [b for b, s in rows if s >= 0.4]
    out = []
    for b in sure:
        if any(o is not b and _iou(o, b) > 0.02 for o in others):
            continue
        d = describe_box(frame_rgb, b)
        if d is not None:
            out.append((b, d))
    return out


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Hellinger distance averaged over the two regions: 0 = identical colours, 1 = nothing in common."""
    d = []
    for k in range(2):
        p, q = a[k * REGION_LEN:(k + 1) * REGION_LEN], b[k * REGION_LEN:(k + 1) * REGION_LEN]
        p, q = p / max(p.sum(), 1e-9), q / max(q.sum(), 1e-9)
        d.append(np.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(p * q))))))
    return float(np.mean(d))


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def summarise(samples: list[tuple[int, np.ndarray]], bin_ms: int = 1000) -> dict | None:
    """One track's descriptions [(t_ms, vector)] -> what is stored: the overall look and one averaged look per `bin_ms`.

    Averaging a second of samples steadies the description (pose and shadow change it from frame to frame);
    keeping them in time order with their times lets the matcher find where a track moved on to someone else."""
    if not samples:
        return None
    bins: dict[int, list[tuple[int, np.ndarray]]] = {}
    for t, v in samples:
        bins.setdefault(int(t) // bin_ms, []).append((int(t), v))
    rows = [(int(np.mean([t for t, _ in b])), np.mean([v for _, v in b], axis=0)) for _, b in sorted(bins.items())]
    return {"version": DESCRIPTOR_VERSION, "vector": [round(float(v), 5) for v in np.mean([v for _, v in samples], axis=0)],
            "samples": len(samples), "per_sample": [[round(float(x), 4) for x in v] for _, v in rows], "times": [t for t, _ in rows]}


def pick_samples(tracks: list[dict], per_track: int = 8, every_ms: int = 1500) -> list[tuple[int, str, list[float]]]:
    """(t_ms, track_id, box) to describe: per track, `per_track` confident, unobstructed boxes spread over its life,
    or one every `every_ms` if that is more.

    A box that overlaps another track's box at the same moment is skipped: its crop would mix two people."""
    by_time: dict[int, list[tuple[str, list[float]]]] = {}
    for tr in tracks:
        for p in tr["points"]:
            by_time.setdefault(int(p[0]) // 100, []).append((tr["track_id"], p[1:5]))
    out = []
    for tr in tracks:
        pts = [p for p in tr["points"] if p[4] - p[2] >= MIN_BOX_H]
        clear = [p for p in pts
                 if all(other == tr["track_id"] or _iou(p[1:5], box) < 0.02 for other, box in by_time.get(int(p[0]) // 100, []))]
        pts = clear or pts
        if not pts:
            continue
        wanted = max(per_track, int((pts[-1][0] - pts[0][0]) // every_ms))
        bins = np.array_split(np.arange(len(pts)), min(wanted, len(pts)))
        for idx in bins:
            best = max((pts[i] for i in idx), key=lambda p: p[5] if len(p) > 5 else 0.0)
            out.append((int(best[0]), tr["track_id"], list(best[1:5])))
    return sorted(out)


def describe_tracks(video_path: Path, tracks: list[dict], per_track: int = 8,
                    progress=None, offset_ms: int = 0) -> dict[str, dict]:
    """track_id -> {"version", "vector", "samples"} from frames of the video (reads forwards, seeks over long gaps).

    `offset_ms`: where in the file the tracks' time 0 is."""
    import cv2

    samples = pick_samples(tracks, per_track)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open {video_path} as a video")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    vectors: dict[str, list[tuple[int, np.ndarray]]] = {}
    position, frame_rgb, frame_at = 0, None, -1
    try:
        for n, (t_ms, tid, box) in enumerate(samples):
            target = int(round((t_ms + offset_ms) * fps / 1000.0))
            if target != frame_at:
                if target < position or target - position > 90:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    position = target
                while position < target and cap.grab():
                    position += 1
                ok, bgr = cap.read()
                position += 1
                if not ok:
                    continue
                frame_rgb, frame_at = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), target
            d = describe_box(frame_rgb, box)
            if d is not None:
                vectors.setdefault(tid, []).append((t_ms, d))
            if progress and n % 50 == 0:
                progress(n / max(1, len(samples)))
    finally:
        cap.release()
    return {tid: summarise(vs) for tid, vs in vectors.items()}
