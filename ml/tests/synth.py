"""Synthetic datasets for the training tests: tiny, generated on the fly, with exact labels."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pbml import court


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_splits(path: Path, assignment: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": {"name": path.stem}, "assignment": assignment}), encoding="utf-8")
    return path


def save_rgb(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    buf.tofile(str(path))


def camera_homography(rng: np.random.Generator, w: int, h: int, jitter: float = 1.0) -> np.ndarray:
    """A plausible behind-the-baseline view: court -> image homography with the far side narrower."""
    j = lambda s: rng.uniform(-s, s) * jitter  # noqa: E731
    near_y, far_y = h * (0.88 + j(0.04)), h * (0.22 + j(0.04))
    near_half, far_half = w * (0.40 + j(0.03)), w * (0.22 + j(0.03))
    cx = w * (0.5 + j(0.03))
    corners = np.array([[cx - near_half, near_y], [cx + near_half, near_y], [cx - far_half, far_y], [cx + far_half, far_y]])
    return cv2.getPerspectiveTransform(court.COURT_POINTS[:4].astype(np.float32), corners.astype(np.float32)).astype(np.float64)


def draw_court(rng: np.random.Generator, w: int, h: int, hom: np.ndarray) -> np.ndarray:
    base = rng.integers(40, 110, size=3)
    img = np.clip(base + rng.normal(0, 6, size=(h, w, 3)), 0, 255).astype(np.uint8)
    pts = court.project(hom, court.COURT_POINTS)
    lines = [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    for a, b in lines:
        # cv2 draws at pixel indices: continuous coordinate c sits at index c - 0.5
        pa, pb = pts[a] - 0.5, pts[b] - 0.5
        cv2.line(img, (int(round(pa[0] * 16)), int(round(pa[1] * 16))), (int(round(pb[0] * 16)), int(round(pb[1] * 16))),
                 (235, 235, 235), 2, cv2.LINE_AA, 4)
    net = court.project(hom, np.array([[-3.048, court.NET_Y_M], [3.048, court.NET_Y_M]])) - 0.5
    cv2.line(img, (int(net[0, 0]), int(net[0, 1])), (int(net[1, 0]), int(net[1, 1])), (20, 20, 20), 3, cv2.LINE_AA)
    return img


def make_court_dataset(root: Path, items: dict[str, str], frames_per_item: int = 6, size: tuple[int, int] = (320, 192),
                       seed: int = 0) -> Path:
    """items: item_id -> split. Each item has its own fixed camera; frames differ only by noise."""
    rng = np.random.default_rng(seed)
    w, h = size
    rows = []
    for item_id in items:
        hom = camera_homography(rng, w, h)
        pts = court.project(hom, court.COURT_POINTS)
        for f in range(frames_per_item):
            img = draw_court(rng, w, h, hom)
            rel = f"frames/{item_id}/{f:04d}.png"
            save_rgb(root / rel, img)
            kps = [[float(x), float(y), 2 if (0 <= x < w and 0 <= y < h) else 0] for x, y in pts]
            rows.append({"item_id": item_id, "image": rel, "keypoints": kps})
    write_jsonl(root / "labels.jsonl", rows)
    return write_splits(root / "splits.json", items)


def draw_player(img: np.ndarray, box: tuple[float, float, float, float], colour: tuple[int, int, int]) -> None:
    """A crude figure (head + body + legs) filling the box."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    cv2.circle(img, (int(cx), int(y1 + h * 0.12)), max(1, int(h * 0.12)), colour, -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(x1), int(y1 + h * 0.24)), (int(x2), int(y1 + h * 0.62)), colour, -1)
    cv2.rectangle(img, (int(x1 + w * 0.1), int(y1 + h * 0.62)), (int(cx - w * 0.08), int(y2)), colour, -1)
    cv2.rectangle(img, (int(cx + w * 0.08), int(y1 + h * 0.62)), (int(x2 - w * 0.1), int(y2)), colour, -1)


def player_box(hom: np.ndarray, court_xy: tuple[float, float], w: int, h: int) -> tuple[float, float, float, float]:
    """Image box of a player standing at a court position (taller when nearer the camera)."""
    foot = court.project(hom, np.array([court_xy]))[0]
    height = h * (0.30 - 0.12 * court_xy[1] / court.COURT_LENGTH_M)
    width = height * 0.36
    return (float(foot[0] - width / 2), float(foot[1] - height), float(foot[0] + width / 2), float(foot[1]))


def random_positions(rng: np.random.Generator) -> list[tuple[float, float]]:
    """Two players per side."""
    near = [(rng.uniform(-2.8, -0.3), rng.uniform(0.3, 5.5)), (rng.uniform(0.3, 2.8), rng.uniform(0.3, 5.5))]
    far = [(rng.uniform(-2.8, -0.3), rng.uniform(7.9, 13.0)), (rng.uniform(0.3, 2.8), rng.uniform(7.9, 13.0))]
    return near + far


PLAYER_COLOURS = [(230, 60, 60), (60, 90, 230), (240, 200, 40), (60, 200, 120)]


def make_detection_dataset(root: Path, items: dict[str, str], frames_per_item: int = 6, size: tuple[int, int] = (480, 288),
                           seed: int = 0) -> Path:
    """Four coloured players on a court, plus grey unlabelled bystanders beside it."""
    rng = np.random.default_rng(seed)
    w, h = size
    rows = []
    for item_id in items:
        hom = camera_homography(rng, w, h)
        for f in range(frames_per_item):
            img = draw_court(rng, w, h, hom)
            for _ in range(int(rng.integers(0, 3))):  # bystanders: same shape, grey, off the court
                bx, bh = rng.choice([rng.uniform(4, w * 0.06), rng.uniform(w * 0.92, w - 14)]), rng.uniform(h * 0.12, h * 0.2)
                by = rng.uniform(h * 0.2, h * 0.7)
                draw_player(img, (bx, by, bx + bh * 0.36, by + bh), (120, 120, 120))
            boxes = []
            for colour, pos in zip(PLAYER_COLOURS, random_positions(rng)):
                box = player_box(hom, pos, w, h)
                draw_player(img, box, colour)
                boxes.append([max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])])
            rel = f"frames/{item_id}/{f:04d}.png"
            save_rgb(root / rel, img)
            rows.append({"item_id": item_id, "image": rel, "boxes": boxes})
    write_jsonl(root / "labels.jsonl", rows)
    return write_splits(root / "splits.json", items)


TINY_RTDETR = {
    "model_type": "rt_detr_v2",
    "backbone_config": {"model_type": "rt_detr_resnet", "depths": [1, 1, 1, 1], "hidden_sizes": [16, 32, 48, 64], "embedding_size": 16,
                        "layer_type": "basic", "out_features": ["stage2", "stage3", "stage4"], "out_indices": [2, 3, 4]},
    "encoder_in_channels": [32, 48, 64], "encoder_hidden_dim": 32, "encoder_ffn_dim": 64, "encoder_attention_heads": 4,
    "d_model": 32, "decoder_in_channels": [32, 32, 32], "decoder_ffn_dim": 64, "decoder_attention_heads": 4, "decoder_layers": 2,
    "num_queries": 20, "num_denoising": 10, "hidden_expansion": 0.5, "id2label": {"0": "person"}, "label2id": {"person": 0},
}

BALL_COLOUR = (215, 245, 60)


def draw_ball(img: np.ndarray, x: float, y: float, radius: float = 2.2) -> None:
    """Anti-aliased disc centred on the continuous point (x, y)."""
    shift = 4
    cv2.circle(img, (int(round((x - 0.5) * 2 ** shift)), int(round((y - 0.5) * 2 ** shift))), int(round(radius * 2 ** shift)),
               BALL_COLOUR, -1, cv2.LINE_AA, shift)


def simulate_rally(rng: np.random.Generator, n_frames: int, w: int, h: int, hom: np.ndarray) -> dict:
    """Four players drifting around their positions and a ball flying between them.

    Returns per-frame player court positions (T, 4, 2), player boxes (T, 4, 4), ball image
    positions (T, 2), ball visibility flags (T,), and the frame and hitter of every hit.
    """
    pos = np.array(random_positions(rng))
    vel = np.zeros_like(pos)
    lo = np.array([[-2.9, 0.2], [0.2, 0.2], [-2.9, 7.6], [0.2, 7.6]])
    hi = np.array([[-0.2, 5.8], [2.9, 5.8], [-0.2, 13.2], [2.9, 13.2]])
    players = np.zeros((n_frames, 4, 2))
    for t in range(n_frames):
        vel = 0.9 * vel + rng.normal(0, 0.012, size=pos.shape)
        pos = np.clip(pos + vel, lo, hi)
        players[t] = pos
    boxes = np.array([[player_box(hom, tuple(players[t, k]), w, h) for k in range(4)] for t in range(n_frames)])
    # ball: arced flights from one hitter's paddle to the next, alternating sides of the net
    hits, hitters = [], []
    t, hitter = int(rng.integers(3, 8)), int(rng.integers(0, 4))
    while t < n_frames - 4:
        hits.append(t)
        hitters.append(hitter)
        hitter = int(rng.choice([2, 3] if hitter < 2 else [0, 1]))
        t += int(rng.integers(9, 18))
    ball = np.full((n_frames, 2), np.nan)
    visible = np.zeros(n_frames, dtype=bool)

    def paddle(frame: int, k: int) -> np.ndarray:
        b = boxes[frame, k]
        return np.array([(b[0] + b[2]) / 2, b[1] + 0.45 * (b[3] - b[1])])

    for i in range(len(hits) - 1):
        f0, f1 = hits[i], hits[i + 1]
        a, b = paddle(f0, hitters[i]), paddle(f1, hitters[i + 1])
        arc = rng.uniform(0.05, 0.25) * h
        for f in range(f0, f1):
            u = (f - f0) / (f1 - f0)
            p = (1 - u) * a + u * b
            p[1] -= arc * 4 * u * (1 - u)
            ball[f] = p
            visible[f] = 0 <= p[0] < w and 0 <= p[1] < h
    return {"players": players, "boxes": boxes, "ball": ball, "visible": visible, "hits": hits[:-1], "hitters": hitters[:-1]}


def make_clip_dataset(root: Path, items: dict[str, str], clips_per_item: int = 2, n_frames: int = 40,
                      size: tuple[int, int] = (320, 192), fps: float = 30.0, seed: int = 0) -> Path:
    """Rally clips with player boxes and ball labels: labels.jsonl serves both TrackClip and BallClip."""
    rng = np.random.default_rng(seed)
    w, h = size
    rows = []
    for item_id in items:
        hom = camera_homography(rng, w, h)
        background = draw_court(rng, w, h, hom)
        for c in range(clips_per_item):
            sim = simulate_rally(rng, n_frames, w, h, hom)
            clip_id = f"{item_id}_c{c}"
            boxes, ball = [], []
            for t in range(n_frames):
                img = np.clip(background.astype(np.int16) + rng.integers(-4, 5, size=background.shape), 0, 255).astype(np.uint8)
                for k in range(4):
                    b = sim["boxes"][t, k]
                    draw_player(img, tuple(b), PLAYER_COLOURS[k])
                    boxes.append({"frame": t, "player": f"p{k}",
                                  "box": [max(0.0, b[0]), max(0.0, b[1]), min(float(w), b[2]), min(float(h), b[3])]})
                if np.isfinite(sim["ball"][t, 0]) and sim["visible"][t]:
                    draw_ball(img, *sim["ball"][t])
                    ball.append({"frame": t, "x": float(sim["ball"][t, 0]), "y": float(sim["ball"][t, 1]), "vis": "visible"})
                else:
                    ball.append({"frame": t, "vis": "out"})
                save_rgb(root / "clips" / clip_id / f"{t:05d}.png", img)
            rows.append({"item_id": item_id, "clip_id": clip_id, "frames": f"clips/{clip_id}", "fps": fps, "boxes": boxes, "ball": ball})
    write_jsonl(root / "labels.jsonl", rows)
    return write_splits(root / "splits.json", items)


# ---------- simulated matches for the timeline models ----------

# shot class -> (flight time in seconds, arc height as a fraction of frame height, hitter distance from the net in metres)
SHOT_PHYSICS = {
    "serve": ((0.85, 1.05), (0.10, 0.14), (6.3, 6.6)),
    "return": ((0.85, 1.05), (0.12, 0.16), (5.8, 6.5)),
    "dink": ((0.40, 0.55), (0.03, 0.06), (2.2, 2.6)),
    "drive": ((0.28, 0.38), (0.00, 0.02), (4.0, 6.0)),
    "lob": ((1.10, 1.40), (0.30, 0.40), (2.5, 5.5)),
}
RALLY_MIX = (["dink", "drive", "lob"], [0.68, 0.25, 0.07])  # after serve and return: imbalanced on purpose


def simulate_match(rng: np.random.Generator, n_rallies: int = 8, fps: float = 30.0, size: tuple[int, int] = (1280, 720)):
    """A whole video as MatchFeatures plus timeline labels.

    Returns (features, rallies [{start_ms, end_ms}], events [{timestamp_ms, actor_track_id, shot_class, rally_id}]).
    Shot classes follow SHOT_PHYSICS, so they can be told apart from ball flight, hitter position
    and the shot's place in the rally; contact times fall between frames.
    """
    from pbml.features import MatchFeatures

    w, h = size
    hom = camera_homography(rng, w, h)
    dt = 1.0 / fps
    times: list[float] = []            # per frame, seconds
    players: list[np.ndarray] = []     # per frame (4, 2) court metres
    ball: list[np.ndarray] = []        # per frame (2,) pixels or NaN
    rallies, events = [], []
    pos = np.array(random_positions(rng))
    target = pos.copy()
    lo = np.array([[-2.9, 0.2], [0.2, 0.2], [-2.9, 6.9], [0.2, 6.9]])
    hi = np.array([[-0.2, 6.5], [2.9, 6.5], [-0.2, 13.2], [2.9, 13.2]])
    now = 0.0

    def paddle(p: np.ndarray, k: int) -> np.ndarray:
        b = player_box(hom, tuple(p[k]), w, h)
        return np.array([(b[0] + b[2]) / 2, b[1] + 0.45 * (b[3] - b[1])])

    def advance(until: float, flight=None) -> None:
        nonlocal now, pos
        while len(times) * dt < until:
            t = len(times) * dt
            pos = np.clip(pos + 0.12 * (target - pos) + rng.normal(0, 0.01, size=pos.shape), lo, hi)
            times.append(t)
            players.append(pos.copy())
            if flight is None or not flight[0] <= t < flight[1]:
                ball.append(np.array([np.nan, np.nan]))
            else:
                u = (t - flight[0]) / (flight[1] - flight[0])
                p = (1 - u) * flight[2] + u * flight[3]
                p[1] -= flight[4] * 4 * u * (1 - u)
                ball.append(p)
        now = until

    def place(k: int, net_distance: float) -> None:
        y = court.NET_Y_M - net_distance if k < 2 else court.NET_Y_M + net_distance
        target[k] = (target[k][0] + rng.normal(0, 0.3), y)

    for r in range(n_rallies):
        advance(now + rng.uniform(4.0, 8.0))  # dead time: no ball, players settle
        n_shots = int(rng.integers(4, 11))
        classes = ["serve", "return"] + list(rng.choice(RALLY_MIX[0], size=n_shots - 2, p=RALLY_MIX[1]))
        hitter = int(rng.integers(0, 4))
        t_hit = now + rng.uniform(0.2, 0.5)
        start = t_hit - 0.3
        advance(t_hit)
        for i, cls in enumerate(classes):
            (f_lo, f_hi), (a_lo, a_hi), (d_lo, d_hi) = SHOT_PHYSICS[cls]
            place(hitter, rng.uniform(d_lo, d_hi))
            pos[hitter] = np.clip(target[hitter], lo[hitter], hi[hitter])  # the hitter is where the shot needs them
            receiver = int(rng.choice([2, 3] if hitter < 2 else [0, 1]))
            flight_s = rng.uniform(f_lo, f_hi)
            events.append({"timestamp_ms": int(round(t_hit * 1000)), "actor_track_id": f"p{hitter}", "shot_class": cls,
                           "rally_id": f"r{r}"})
            a, b = paddle(pos, hitter), paddle(pos, receiver)
            advance(t_hit + flight_s, flight=(t_hit, t_hit + flight_s, a, b, rng.uniform(a_lo, a_hi) * h))
            t_hit += flight_s
            hitter = receiver
        rallies.append({"start_ms": int(round(start * 1000)), "end_ms": int(round(t_hit * 1000))})
    advance(now + 3.0)

    n = len(times)
    xy = np.stack(players)
    boxes = np.array([[player_box(hom, tuple(xy[t, k]), w, h) for k in range(4)] for t in range(n)])
    boxes = boxes / np.array([w, h, w, h])
    ball_px = np.stack(ball)
    ball_px[(ball_px[:, 0] < 0) | (ball_px[:, 0] >= w) | (ball_px[:, 1] < 0) | (ball_px[:, 1] >= h)] = np.nan
    mf = MatchFeatures(fps=fps, t_ms=np.round(np.array(times) * 1000).astype(np.int64), players_xy=xy, players_box=boxes,
                       ball_xy=ball_px / np.array([w, h]), ball_conf=np.isfinite(ball_px[:, 0]).astype(np.float32),
                       track_slots={f"p{k}": k for k in range(4)})
    return mf, rallies, events


def make_timeline_dataset(root: Path, items: dict[str, str], n_rallies: int = 8, seed: int = 0) -> Path:
    """labels.jsonl with features, rallies and events for every item: serves all three timeline components."""
    rng = np.random.default_rng(seed)
    rows = []
    for item_id in items:
        mf, rallies, events = simulate_match(rng, n_rallies)
        mf.save(root / "features" / f"{item_id}.npz")
        rows.append({"item_id": item_id, "features": f"features/{item_id}.npz", "rallies": rallies, "events": events})
    write_jsonl(root / "labels.jsonl", rows)
    return write_splits(root / "splits.json", items)
