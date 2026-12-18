"""A small rally simulator. It produces sample matches for the demo workspace and data for tests.

Nothing here is real match data. Everything built from it is stored with `is_sample = True`
and the dashboard labels it as sample data. The simulator plays side-out doubles: serve, return,
third shot, then exchanges; players move from the baseline towards the kitchen line, and the
team that gets both players to the line first wins a little more often, so the analytics have a
real pattern to find.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import cv2
import numpy as np
from pbml import court

HZ = 10
STEP_MS = 1000 // HZ
L, NET = court.COURT_LENGTH_M, court.NET_Y_M
IMAGE_W, IMAGE_H = 1280, 720
# Where a fixed, elevated camera behind the near baseline would see the four court corners.
_CORNERS_PX = np.float32([[170, 668], [1110, 668], [468, 232], [812, 232]])
SIM_VERSION = "sample-sim-0.1"


def camera_homography() -> np.ndarray:
    """Court metres -> image pixels for the simulated camera."""
    return cv2.getPerspectiveTransform(np.float32(court.COURT_POINTS[:4]), _CORNERS_PX).astype(np.float64)


def landmarks_px() -> dict[str, list[float]]:
    pts = court.project(camera_homography(), court.COURT_POINTS)
    return {name: [round(float(x), 2), round(float(y), 2)] for name, (x, y) in zip(court.LANDMARK_NAMES, pts)}


@dataclass
class SimShot:
    t_ms: int
    cls: str
    player: int            # 0, 1 = us; 2, 3 = them


@dataclass
class SimRally:
    start_ms: int
    end_ms: int
    game: int
    winner: str
    ended_by: str
    server_team: str
    shots: list[SimShot] = field(default_factory=list)


@dataclass
class SimMatch:
    rallies: list[SimRally]
    score: list[dict]
    t_ms: np.ndarray           # (T,)
    positions: np.ndarray      # (T, 4, 2) court metres
    duration_ms: int

    def boxes(self, player: int) -> list[list[float]]:
        """[[t_ms, x1, y1, x2, y2, confidence], ...] for one player in the simulated camera's image."""
        h = camera_homography()
        xy = self.positions[:, player]
        feet = court.project(h, xy)
        scale = np.linalg.norm(court.project(h, xy + [0.5, 0]) - court.project(h, xy - [0.5, 0]), axis=1)   # pixels per metre across
        height, width = 1.55 * scale, 0.62 * scale
        return [[int(t), round(float(fx - w / 2), 1), round(float(fy - hh), 1), round(float(fx + w / 2), 1), round(float(fy), 1), 0.9]
                for t, (fx, fy), hh, w in zip(self.t_ms, feet, height, width)]


_GAP = {"serve": 1400, "return": 1500, "drop": 1500, "drive": 950, "dink": 1250, "volley": 900, "lob": 2000, "overhead": 800, "reset": 1200}


def _spot(team: str, slot: int, where: str, near: str, rng: random.Random) -> tuple[float, float]:
    y = {"base": -0.35, "mid": 3.3, "kitchen": NET - 2.45}[where] + rng.uniform(-0.15, 0.15)
    x = (-1.5 if slot == 0 else 1.5) + rng.uniform(-0.25, 0.25)
    return (x, y) if team == near else (-x, L - y)


def simulate(seed: int, points_to_win: int = 11, best_of: int = 3, us_skill: float = 0.03, third_drop: tuple[float, float] = (0.6, 0.6),
             gap_s: tuple[float, float] = (12.0, 20.0)) -> SimMatch:
    """Play a match. `third_drop` is each team's chance (us, them) of choosing a drop as the third shot."""
    rng = random.Random(seed)
    team_of = ["us", "us", "them", "them"]
    members = {"us": [0, 1], "them": [2, 3]}
    way: list[list[tuple[int, float, float]]] = [[] for _ in range(4)]
    rallies: list[SimRally] = []
    score: list[dict] = []
    wins = {"us": 0, "them": 0}
    t = 6000
    server_team = "us"
    serve_slot = {"us": 0, "them": 0}
    game = 0
    while max(wins.values()) <= best_of // 2:
        game += 1
        near = "us" if game % 2 == 1 else "them"
        pts = {"us": 0, "them": 0}
        while not (max(pts.values()) >= points_to_win and abs(pts["us"] - pts["them"]) >= 2):
            rcv_team = "them" if server_team == "us" else "us"
            server = members[server_team][serve_slot[server_team] % 2]
            receiver = members[rcv_team][rng.randrange(2)]
            where = {p: "base" for p in range(4)}
            where[members[rcv_team][1 - members[rcv_team].index(receiver)]] = "kitchen"
            pos = {p: _spot(team_of[p], members[team_of[p]].index(p), where[p], near, rng) for p in range(4)}
            for p in range(4):
                way[p].append((t - 1500, *pos[p]))

            def move(p: int, to: str, depart: int, arrive: int) -> None:
                way[p].append((depart, *pos[p]))
                where[p] = to
                pos[p] = _spot(team_of[p], members[team_of[p]].index(p), to, near, rng)
                way[p].append((arrive, *pos[p]))

            shots: list[SimShot] = []
            at_kitchen_by_5 = {"us": False, "them": False}

            def hit(p: int, cls: str, when: int) -> None:
                x, y = pos[p]
                pos[p] = (max(-3.3, min(3.3, x + rng.uniform(-0.7, 0.7))), y + rng.uniform(-0.2, 0.2))
                way[p].append((when, *pos[p]))
                shots.append(SimShot(when, cls, p))
                if len(shots) <= 5:
                    for team in ("us", "them"):
                        if all(where[m] == "kitchen" and way[m][-1][0] <= when for m in members[team]):
                            at_kitchen_by_5[team] = True

            now = t
            hit(server, "serve", now)
            over = rng.random() < 0.03
            if not over:
                now += _GAP["serve"]
                hit(receiver, "return", now)
                over = rng.random() < 0.04
            if not over:
                if rng.random() < 0.85:
                    move(receiver, "kitchen", now + 200, now + _GAP["return"] + 700)
                now += _GAP["return"]
                third = "drop" if rng.random() < third_drop[0 if server_team == "us" else 1] else "drive"
                hit(members[server_team][rng.randrange(2)], third, now)
                advance = rng.random() < (0.72 if third == "drop" else 0.30)
                for m in members[server_team]:
                    move(m, "kitchen" if advance else "mid", now + 200, now + _GAP[third] + 1100)
                turn, prev = rcv_team, third
                while len(shots) < 28:
                    now += _GAP[prev] + rng.randint(-150, 150)
                    all_up = all(where[p] == "kitchen" for p in range(4))
                    if prev == "lob":
                        cls = "overhead"
                    elif all_up:
                        cls = rng.choices(["dink", "volley", "drive", "lob", "reset", "drop"], [60, 15, 10, 5, 5, 5])[0]
                    else:
                        cls = rng.choices(["drive", "drop", "volley", "reset", "lob", "dink"], [30, 22, 18, 14, 6, 10])[0]
                    hit(members[turn][rng.randrange(2)], cls, now)
                    if not all_up and rng.random() < 0.5:   # the team still back keeps working forward
                        for m in members[turn]:
                            if where[m] != "kitchen":
                                move(m, "kitchen", now + 200, now + 1600)
                    if rng.random() < 0.15 + (0.12 if cls in ("drive", "overhead") else 0.0):
                        break
                    turn, prev = ("them" if turn == "us" else "us"), cls

            p_us = 0.5 + us_skill + 0.18 * (int(at_kitchen_by_5["us"]) - int(at_kitchen_by_5["them"]))
            winner = "us" if rng.random() < p_us else "them"
            last_team = team_of[shots[-1].player]
            ended_by = ("winner" if winner == last_team else "error") if rng.random() < 0.82 else "unknown"
            end = shots[-1].t_ms + 1300
            for p in range(4):
                way[p].append((end, *pos[p]))
            rallies.append(SimRally(t - 900, end, game, winner, ended_by, server_team, shots))
            if winner == server_team:
                pts[server_team] += 1
                serve_slot[server_team] += 1
            else:
                server_team = rcv_team
            t = end + int(rng.uniform(*gap_s) * 1000)
        score.append(dict(pts))
        wins["us" if pts["us"] > pts["them"] else "them"] += 1
        t += 20000

    duration = rallies[-1].end_ms + 5000
    times = np.arange(0, duration, STEP_MS)
    noise = np.random.default_rng(seed)
    positions = np.zeros((len(times), 4, 2))
    for p in range(4):
        pts_ = sorted(way[p])
        wt = np.array([w[0] for w in pts_], dtype=np.float64)
        positions[:, p, 0] = np.interp(times, wt, [w[1] for w in pts_])
        positions[:, p, 1] = np.interp(times, wt, [w[2] for w in pts_])
    positions += noise.normal(0.0, 0.03, positions.shape)
    return SimMatch(rallies=rallies, score=score, t_ms=times, positions=positions, duration_ms=int(duration))


# ---------- synthetic footage ----------

def _ball_xy(sim: SimMatch, t: float) -> tuple[float, float, float] | None:
    """Ball position on the court plane at time t, plus a 0..1 arc phase, or None between rallies."""
    for rally in sim.rallies:
        if rally.start_ms <= t <= rally.end_ms and rally.shots:
            shots = rally.shots
            if t < shots[0].t_ms:
                return None
            for a, b in zip(shots, shots[1:]):
                if a.t_ms <= t <= b.t_ms:
                    w = (t - a.t_ms) / max(1, b.t_ms - a.t_ms)
                    pa = sim.positions[min(len(sim.t_ms) - 1, a.t_ms // STEP_MS), a.player]
                    pb = sim.positions[min(len(sim.t_ms) - 1, b.t_ms // STEP_MS), b.player]
                    x, y = pa + w * (pb - pa)
                    return float(x), float(y), float(w)
            return None
    return None


def render_video(sim: SimMatch, path, fps: int = 15, size: tuple[int, int] = (IMAGE_W, IMAGE_H)) -> dict:
    """Draw the simulated match as a video from the simulated camera. Returns {"codec", "frames"}.

    The frames carry a visible "synthetic sample footage" label so they cannot be mistaken for a real match.
    """
    width, height = size
    sx, sy = width / IMAGE_W, height / IMAGE_H
    h = np.diag([sx, sy, 1.0]) @ camera_homography()
    base = np.full((height, width, 3), (58, 46, 34), dtype=np.uint8)
    apron = court.project(h, [[-5.2, -3.4], [5.2, -3.4], [5.2, L + 3.0], [-5.2, L + 3.0]]).astype(np.int32)
    cv2.fillPoly(base, [apron], (92, 70, 40))
    surface = court.project(h, court.COURT_POINTS[[0, 1, 3, 2]]).astype(np.int32)
    cv2.fillPoly(base, [surface], (150, 96, 34))
    half, near_k, far_k = court.COURT_WIDTH_M / 2, NET - court.KITCHEN_DEPTH_M, NET + court.KITCHEN_DEPTH_M
    for band in ([[-half, near_k], [half, near_k], [half, NET], [-half, NET]], [[-half, NET], [half, NET], [half, far_k], [-half, far_k]]):
        cv2.fillPoly(base, [court.project(h, band).astype(np.int32)], (134, 118, 46))
    lines = [((-half, 0), (half, 0)), ((half, 0), (half, L)), ((half, L), (-half, L)), ((-half, L), (-half, 0)),
             ((-half, near_k), (half, near_k)), ((-half, far_k), (half, far_k)), ((0, 0), (0, near_k)), ((0, far_k), (0, L))]
    for a, b in lines:
        pa, pb = court.project(h, [a, b]).astype(int)
        cv2.line(base, tuple(pa), tuple(pb), (236, 240, 240), max(1, round(2 * sx)), cv2.LINE_AA)
    net_a, net_b = court.project(h, [[-half - 0.3, NET], [half + 0.3, NET]]).astype(int)
    net_h = int(round(26 * sy))
    cv2.rectangle(base, (int(net_a[0]), int(net_a[1]) - net_h), (int(net_b[0]), int(net_b[1])), (40, 40, 40), -1)
    cv2.line(base, (int(net_a[0]), int(net_a[1]) - net_h), (int(net_b[0]), int(net_b[1]) - net_h), (240, 240, 240), max(1, round(2 * sx)))
    cv2.putText(base, "SYNTHETIC SAMPLE FOOTAGE - NOT A REAL MATCH", (int(18 * sx), int(height - 18 * sy)), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * sx,
                (235, 235, 235), max(1, round(1.5 * sx)), cv2.LINE_AA)

    colours = [(58, 255, 212), (58, 255, 212), (232, 242, 246), (232, 242, 246)]   # BGR: lime for us, ivory for them
    path = str(path)
    writer, codec = None, None
    for fourcc in (("avc1", "H264", "VP90", "VP80") if path.endswith((".mp4", ".webm")) else ("mp4v",)):
        if path.endswith(".webm") and not fourcc.startswith("VP"):
            continue
        if path.endswith(".mp4") and fourcc.startswith("VP"):
            continue
        candidate = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
        if candidate.isOpened():
            writer, codec = candidate, fourcc
            break
        candidate.release()
    if writer is None:
        raise RuntimeError(f"OpenCV on this machine cannot write {path}")
    frames = int(sim.duration_ms / 1000 * fps)
    try:
        for n in range(frames):
            t = n * 1000.0 / fps
            i = min(len(sim.t_ms) - 1, int(t // STEP_MS))
            frame = base.copy()
            order = sorted(range(4), key=lambda p: -sim.positions[i, p, 1])   # far players first
            for p in order:
                x, y = sim.positions[i, p]
                (fx, fy), (ax, _), (bx, _) = court.project(h, [[x, y], [x - 0.5, y], [x + 0.5, y]])
                scale = abs(bx - ax)
                body_h, body_w = 1.55 * scale, 0.5 * scale
                cv2.ellipse(frame, (int(fx), int(fy)), (int(body_w * 0.7), max(2, int(body_w * 0.22))), 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)
                cv2.rectangle(frame, (int(fx - body_w / 2), int(fy - body_h * 0.78)), (int(fx + body_w / 2), int(fy - body_h * 0.05)), colours[p], -1)
                cv2.circle(frame, (int(fx), int(fy - body_h * 0.88)), max(2, int(body_w * 0.36)), (150, 180, 215), -1, cv2.LINE_AA)
            ball = _ball_xy(sim, t)
            if ball is not None:
                (bx_, by_), (ax, _), (cx, _) = court.project(h, [[ball[0], ball[1]], [ball[0] - 0.5, ball[1]], [ball[0] + 0.5, ball[1]]])
                lift = 4 * ball[2] * (1 - ball[2]) * 1.6 * abs(cx - ax)
                cv2.circle(frame, (int(bx_), int(by_ - lift - 0.9 * abs(cx - ax))), max(2, int(0.07 * abs(cx - ax)) + 1), (60, 235, 250), -1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return {"codec": codec, "frames": frames, "fps": fps, "width": width, "height": height}
