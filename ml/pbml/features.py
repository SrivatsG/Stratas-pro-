"""Per-frame match features: the input of the timeline models (rallies, contacts, shot classes).

One .npz per video, built from the perception outputs (player tracks, ball track, optionally
pose). The timeline models never see pixels, so they are small, fast to train and easy to
retrain when labels change.

Arrays (T = frames, 4 player slots: slots 0-1 are one team, slots 2-3 the other):

    fps          float
    t_ms         (T,)          int64    time of each frame, strictly increasing
    players_xy   (T, 4, 2)     float32  court position in metres (pbml.court frame), NaN = missing
    players_box  (T, 4, 4)     float32  box x1, y1, x2, y2 as a fraction of frame width / height, NaN = missing
    ball_xy      (T, 2)        float32  ball centre as a fraction of frame width / height, NaN = missing
    ball_conf    (T,)          float32  ball detector score, 0 when missing
    pose         (T, 4, 17, 2) float32  optional; COCO joints as a fraction of the player's box, NaN = missing
    track_slots  JSON          track id -> slot, so labels that name a track can find its slot
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .court import COURT_WIDTH_M, NET_Y_M

SLOTS = 4
POSE_JOINTS = 17


@dataclass
class MatchFeatures:
    fps: float
    t_ms: np.ndarray
    players_xy: np.ndarray
    players_box: np.ndarray
    ball_xy: np.ndarray
    ball_conf: np.ndarray
    pose: np.ndarray | None = None
    track_slots: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t_ms = np.asarray(self.t_ms, dtype=np.int64)
        t = len(self.t_ms)
        self.players_xy = np.asarray(self.players_xy, dtype=np.float32)
        self.players_box = np.asarray(self.players_box, dtype=np.float32)
        self.ball_xy = np.asarray(self.ball_xy, dtype=np.float32)
        self.ball_conf = np.nan_to_num(np.asarray(self.ball_conf, dtype=np.float32), nan=0.0)
        shapes = {"players_xy": (t, SLOTS, 2), "players_box": (t, SLOTS, 4), "ball_xy": (t, 2), "ball_conf": (t,)}
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        if self.pose is not None:
            self.pose = np.asarray(self.pose, dtype=np.float32)
            if self.pose.shape != (t, SLOTS, POSE_JOINTS, 2):
                raise ValueError(f"pose has shape {self.pose.shape}, expected {(t, SLOTS, POSE_JOINTS, 2)}")
        if t < 2 or np.any(np.diff(self.t_ms) <= 0):
            raise ValueError("t_ms needs at least 2 strictly increasing frame times")
        if not self.fps > 0:
            raise ValueError("fps must be positive")
        if any(not 0 <= s < SLOTS for s in self.track_slots.values()):
            raise ValueError(f"track_slots values must be 0..{SLOTS - 1}")

    def __len__(self) -> int:
        return len(self.t_ms)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"fps": np.float64(self.fps), "t_ms": self.t_ms, "players_xy": self.players_xy, "players_box": self.players_box,
                  "ball_xy": self.ball_xy, "ball_conf": self.ball_conf, "track_slots": np.array(json.dumps(self.track_slots))}
        if self.pose is not None:
            arrays["pose"] = self.pose
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "MatchFeatures":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls(fps=float(z["fps"]), t_ms=z["t_ms"], players_xy=z["players_xy"], players_box=z["players_box"],
                       ball_xy=z["ball_xy"], ball_conf=z["ball_conf"], pose=z["pose"] if "pose" in z.files else None,
                       track_slots=json.loads(str(z["track_slots"])) if "track_slots" in z.files else {})

    def frame_at(self, time_ms: float) -> float:
        """Fractional frame index of a time (clamped to the video)."""
        return float(np.interp(time_ms, self.t_ms, np.arange(len(self.t_ms))))

    def time_at(self, frame: float) -> float:
        return float(np.interp(frame, np.arange(len(self.t_ms)), self.t_ms))

    def decimate(self, target_fps: float) -> "MatchFeatures":
        """Keep every n-th frame so the rate is close to `target_fps` (never upsamples)."""
        step = max(1, int(round(self.fps / target_fps)))
        if step == 1:
            return self
        idx = np.arange(0, len(self.t_ms), step)
        return MatchFeatures(self.fps / step, self.t_ms[idx], self.players_xy[idx], self.players_box[idx], self.ball_xy[idx],
                             self.ball_conf[idx], None if self.pose is None else self.pose[idx], dict(self.track_slots))


# ---------- building from perception outputs ----------

def assign_slots(tracks: list[dict]) -> dict[str, int]:
    """track id -> slot.

    With team labels ("us" / "them") the slots follow identity: us -> 0, 1 and them -> 2, 3,
    ordered by player_id; fragments of the same player share a slot.
    Without them, tracks are split by the side of the net they spend most time on (near side ->
    0, 1; far side -> 2, 3) and packed so that tracks sharing a slot never overlap in time.
    """
    slots: dict[str, int] = {}
    if tracks and all(t.get("team") in ("us", "them") for t in tracks):
        for team, base in (("us", 0), ("them", 2)):
            players = sorted({str(t.get("player_id") or t["track_id"]) for t in tracks if t["team"] == team})
            if len(players) > 2:
                raise ValueError(f"team {team!r} has {len(players)} players; expected at most 2")
            for t in tracks:
                if t["team"] == team:
                    slots[str(t["track_id"])] = base + players.index(str(t.get("player_id") or t["track_id"]))
        return slots
    spans = []
    for t in tracks:
        pts = [p for p in t["points"] if p.get("court_xy_m") is not None]
        if not pts:
            continue
        ys = np.array([p["court_xy_m"][1] for p in pts])
        spans.append({"id": str(t["track_id"]), "start": pts[0]["t_ms"], "end": pts[-1]["t_ms"], "far": bool(np.median(ys) > NET_Y_M),
                      "first": np.array(pts[0]["court_xy_m"]), "last": np.array(pts[-1]["court_xy_m"]), "n": len(pts)})
    for far, base in ((False, 0), (True, 2)):
        state: list[dict | None] = [None, None]  # last track placed in each slot of this side
        for s in sorted((s for s in spans if s["far"] == far), key=lambda s: (s["start"], -s["n"])):
            free = [k for k in (0, 1) if state[k] is None or state[k]["end"] < s["start"]]
            if not free:
                continue  # a third simultaneous track on one side: not one of the two players
            def cost(k: int) -> float:
                return 0.0 if state[k] is None else float(np.linalg.norm(state[k]["last"] - s["first"]))
            k = min(free, key=lambda k: (state[k] is None, cost(k)))  # prefer continuing the nearest ended track
            state[k] = s
            slots[s["id"]] = base + k
    return slots


def build_features(tracks: list[dict], ball: list[dict], *, fps: float, n_frames: int, frame_wh: tuple[int, int],
                   pose: dict[str, dict[int, np.ndarray]] | None = None, slots: dict[str, int] | None = None) -> MatchFeatures:
    """Assemble MatchFeatures for one video.

    tracks   Track records (shared/schemas shape): track_id, team, player_id and points with
             t_ms, bbox_xyxy (pixels) and court_xy_m
    ball     [{"t_ms", "x", "y", "confidence"}] in pixels; frames without a ball are simply absent
    pose     optional: track id -> {frame index -> (17, 2) joints in pixels}
    """
    if n_frames < 2:
        raise ValueError("need at least 2 frames")
    w, h = frame_wh
    slots = assign_slots(tracks) if slots is None else slots
    t_ms = np.round(np.arange(n_frames) * 1000.0 / fps).astype(np.int64)

    def frame_of(time_ms: float) -> int:
        return int(round(time_ms * fps / 1000.0))

    players_xy = np.full((n_frames, SLOTS, 2), np.nan, dtype=np.float32)
    players_box = np.full((n_frames, SLOTS, 4), np.nan, dtype=np.float32)
    pose_arr = np.full((n_frames, SLOTS, POSE_JOINTS, 2), np.nan, dtype=np.float32) if pose is not None else None
    for t in tracks:
        slot = slots.get(str(t["track_id"]))
        if slot is None:
            continue
        for p in t["points"]:
            f = frame_of(p["t_ms"])
            if not 0 <= f < n_frames:
                continue
            x1, y1, x2, y2 = p["bbox_xyxy"]
            players_box[f, slot] = (x1 / w, y1 / h, x2 / w, y2 / h)
            if p.get("court_xy_m") is not None:
                players_xy[f, slot] = p["court_xy_m"]
            joints = (pose or {}).get(str(t["track_id"]), {}).get(f)
            if pose_arr is not None and joints is not None and x2 > x1 and y2 > y1:
                pose_arr[f, slot] = (np.asarray(joints, dtype=np.float32) - (x1, y1)) / (x2 - x1, y2 - y1)
    ball_xy = np.full((n_frames, 2), np.nan, dtype=np.float32)
    ball_conf = np.zeros(n_frames, dtype=np.float32)
    for b in ball:
        f = frame_of(b["t_ms"])
        if 0 <= f < n_frames and b.get("confidence", 1.0) >= ball_conf[f]:
            ball_xy[f] = (b["x"] / w, b["y"] / h)
            ball_conf[f] = b.get("confidence", 1.0)
    return MatchFeatures(fps, t_ms, players_xy, players_box, ball_xy, ball_conf, pose_arr, slots)


# ---------- model inputs ----------

def velocity(x: np.ndarray, dt: float) -> np.ndarray:
    """Per-step rate of change along axis 0, ignoring NaNs: central difference where both
    neighbours exist, one-sided where one does, 0 otherwise."""
    v = np.zeros_like(x, dtype=np.float32)
    if len(x) < 2:
        return v
    fwd = (x[1:] - x[:-1]) / dt
    central = np.full_like(v, np.nan)
    central[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    forward = np.full_like(v, np.nan)
    forward[:-1] = fwd
    backward = np.full_like(v, np.nan)
    backward[1:] = fwd
    for cand in (backward, forward, central):  # later candidates take priority
        ok = np.isfinite(cand)
        v[ok] = cand[ok]
    v[~np.isfinite(x)] = 0.0
    return v


# Layout of timeline_features columns; the slot permutation augmentation relies on it.
PLAYER_BLOCK = 5    # x, y, vx, vy, present
BALL_BLOCK = 8      # x, y, vx, vy, ax, ay, present, confidence
RELATION_BLOCK = 3  # ball offset from the player's box centre (x, y, in box heights), valid
TIMELINE_DIM = SLOTS * PLAYER_BLOCK + BALL_BLOCK + SLOTS * RELATION_BLOCK


def timeline_features(mf: MatchFeatures) -> np.ndarray:
    """(T, TIMELINE_DIM) float32 model input for rally segmentation and contact spotting.

    Everything is scaled to roughly -1..1 and missing values are zero with a presence flag.
    """
    t = len(mf)
    dt = 1.0 / mf.fps
    out = np.zeros((t, TIMELINE_DIM), dtype=np.float32)
    xy = mf.players_xy.astype(np.float32)
    present = np.isfinite(xy).all(axis=2)
    vel = velocity(xy, dt)
    pos = np.nan_to_num(xy, nan=0.0)
    for s in range(SLOTS):
        c = s * PLAYER_BLOCK
        out[:, c] = np.where(present[:, s], pos[:, s, 0] / (COURT_WIDTH_M / 2), 0.0)
        out[:, c + 1] = np.where(present[:, s], (pos[:, s, 1] - NET_Y_M) / NET_Y_M, 0.0)
        out[:, c + 2] = np.clip(vel[:, s, 0] / 5.0, -3, 3)
        out[:, c + 3] = np.clip(vel[:, s, 1] / 5.0, -3, 3)
        out[:, c + 4] = present[:, s]
    b0 = SLOTS * PLAYER_BLOCK
    ball = mf.ball_xy.astype(np.float32)
    ball_ok = np.isfinite(ball).all(axis=1)
    bvel = velocity(ball, dt)
    bacc = velocity(np.where(ball_ok[:, None], bvel, np.nan), dt)
    out[:, b0:b0 + 2] = np.where(ball_ok[:, None], ball * 2 - 1, 0.0)
    out[:, b0 + 2:b0 + 4] = np.clip(bvel / 2.0, -3, 3)
    out[:, b0 + 4:b0 + 6] = np.clip(bacc / 50.0, -3, 3)
    out[:, b0 + 6] = ball_ok
    out[:, b0 + 7] = mf.ball_conf
    r0 = b0 + BALL_BLOCK
    box = mf.players_box.astype(np.float32)
    for s in range(SLOTS):
        ok = ball_ok & np.isfinite(box[:, s]).all(axis=1)
        height = np.maximum(box[:, s, 3] - box[:, s, 1], 1e-3)
        cx, cy = (box[:, s, 0] + box[:, s, 2]) / 2, (box[:, s, 1] + box[:, s, 3]) / 2
        c = r0 + s * RELATION_BLOCK
        with np.errstate(invalid="ignore"):
            out[:, c] = np.where(ok, np.clip((ball[:, 0] - cx) / height, -5, 5), 0.0)
            out[:, c + 1] = np.where(ok, np.clip((ball[:, 1] - cy) / height, -5, 5), 0.0)
        out[:, c + 2] = ok
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def permute_slots(x: np.ndarray, perm: list[int]) -> np.ndarray:
    """Reorder the player slots of timeline features: new slot k takes the columns of old slot perm[k]."""
    out = x.copy()
    r0 = SLOTS * PLAYER_BLOCK + BALL_BLOCK
    for k, src in enumerate(perm):
        out[..., k * PLAYER_BLOCK:(k + 1) * PLAYER_BLOCK] = x[..., src * PLAYER_BLOCK:(src + 1) * PLAYER_BLOCK]
        out[..., r0 + k * RELATION_BLOCK:r0 + (k + 1) * RELATION_BLOCK] = x[..., r0 + src * RELATION_BLOCK:r0 + (src + 1) * RELATION_BLOCK]
    return out


# Slot orders that keep team mates together: swap within a team and / or swap the teams.
SLOT_PERMUTATIONS = [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 0, 1], [2, 3, 1, 0], [3, 2, 1, 0]]
