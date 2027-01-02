"""Where one point ends and the next one starts, read from how the players move.

The rules of pickleball give every serve the same picture: the receiver waits behind the baseline
and then comes in after the return, because the kitchen line is where points are won. After the
point somebody walks back to the baseline again. So on each side of the net this follows the player
furthest from it: a walk back that lasts ends a point, and coming in again means a serve was just hit.

It needs calibrated player tracks. A side that never leaves the baseline gives no signal, and neither
does one whose baseline is out of the picture; one side is enough. Singles players often stay back, so
expect little there. Nothing here looks at sound or at the ball.
"""

from __future__ import annotations

import numpy as np

NET_Y_M = 13.4112 / 2
DEFAULTS = {
    "step_s": 0.2,
    "deep_m": 5.5,            # this far from the net is waiting at the baseline (which is at 6.7 m)
    "inside_m": 5.0,          # nearer than this is back in the court
    "wait_s": 3.0,            # shorter stays at the baseline are lobs and side steps within a point
    "come_in_m": 2.0,         # a receiver gains at least this much ...
    "come_in_s": 3.0,         # ... within this time; strolling back between points is slower
    "kitchen_m": 2.6,         # the other side already all at the kitchen line (2.1 m): no serve was hit
    "serve_before_s": 1.5,    # the serve is hit about this long before the receiver comes in
    "walk_m_s": 0.3,          # the walk back starts where the distance begins to grow faster than this
    "walk_max_s": 6.0,
    "max_wait_s": 30.0,       # a longer wait is not trusted to be one break between two points
    "lost_s": 3.5,            # the tracking may lose a waiting player this long
    "max_speed_m_s": 5.0,     # a faster change is another person being seen, not the player moving
    "max_jump_m": 3.0,        # and so is a bigger step, however long the player was lost
}


def side_depth(tracks: list[dict], duration_s: float, step: float) -> np.ndarray:
    """(2, n) distance from the net (m) of the deepest player on the near and the far side; NaN where nobody is seen."""
    n = int(duration_s / step) + 1
    depth = np.full((2, n), np.nan)
    half = max(1, int(round(0.4 / step)))
    for track in tracks:
        pts = [(q["t_ms"] / 1000.0, *q["court_xy_m"]) for q in track.get("points", []) if q.get("court_xy_m") is not None]
        if len(pts) < 3:
            continue
        t, x, y = np.array(pts, dtype=float).T
        on = (np.abs(x) <= 4.5) & (y >= -4.0) & (y <= 2 * NET_Y_M + 4.0)
        if on.sum() < 3:
            continue
        side = int(np.median(y[on]) > NET_Y_M)
        on &= (y > NET_Y_M) == bool(side)
        cell = (t[on] / step).astype(int)
        own = np.full(n, np.nan)
        for k in np.unique(cell[(cell >= 0) & (cell < n)]):
            own[k] = np.median(np.abs(y[on][cell == k] - NET_Y_M))
        seen = np.flatnonzero(np.isfinite(own))
        smooth = np.full(n, np.nan)
        for k in seen:                                        # single wild positions do not count
            around = own[max(0, k - half):k + half + 1]
            around = around[np.isfinite(around)]
            if len(around) >= 2:
                smooth[k] = np.median(around)
        depth[side] = np.fmax(depth[side], smooth)
    return depth


def _same_player(d: np.ndarray, p: dict) -> np.ndarray:
    """`d` without jumps no player can make, which are somebody else (a spectator, say) seen for a moment."""
    out, last = d.copy(), None
    for k in np.flatnonzero(np.isfinite(d)):
        gap_s = (k - last) * p["step_s"] if last is not None else None
        if last is not None and gap_s <= p["lost_s"] and abs(d[k] - d[last]) > min(p["max_jump_m"], max(1.0, p["max_speed_m_s"] * gap_s)):
            out[k] = np.nan
        else:
            last = k
    return out


def _waits(d: np.ndarray, p: dict) -> list[tuple[int, int]]:
    """[first, last] steps of each stay at the baseline of at least wait_s."""
    lost = int(round(p["lost_s"] / p["step_s"]))
    waits, start, last = [], None, None
    for k in np.flatnonzero(np.isfinite(d)):
        if start is not None and (k - last > lost or d[k] < p["inside_m"]):
            waits.append((start, last))
            start = None
        if d[k] >= p["deep_m"]:
            start = k if start is None else start
            last = k
    if start is not None:
        waits.append((start, last))
    return [(a, b) for a, b in waits if (b - a) * p["step_s"] >= p["wait_s"]]


def find_resets(tracks: list[dict] | None, duration_s: float, params: dict | None = None) -> list[dict]:
    """Breaks between points, time ascending: [{"from_s", "to_s", "ended": a point was seen to end at from_s,
    "serve": a serve was seen at about to_s}]. Nobody plays between from_s and to_s."""
    p = {**DEFAULTS, **(params or {})}
    step = p["step_s"]
    depth = [_same_player(d, p) for d in side_depth(tracks or [], duration_s, step)]
    second = int(round(1.0 / step))
    found = []
    for side in (0, 1):
        d, other = depth[side], depth[1 - side]
        for a, b in _waits(d, p):
            before = d[max(0, a - 2 * second):a]
            ended = bool(np.isfinite(before).any() and np.nanmin(before) < p["deep_m"])
            k = a
            while ended and k >= second and (a - k) * step < p["walk_max_s"]:    # back to where the walk began
                if not np.isfinite(d[k - second]) or d[k] - d[k - second] < p["walk_m_s"]:
                    break
                k -= 1
            after = d[b:b + int(p["come_in_s"] / step) + 1]
            waited = np.nanmax(d[max(a, b - second):b + 1])
            across = other[max(0, b - second):b + 1]
            at_kitchen = bool(np.isfinite(across).any() and np.nanmax(across) <= p["kitchen_m"])
            serve = bool(np.nanmin(after) <= waited - p["come_in_m"]) and not at_kitchen
            start, stop = k * step, max(k * step, b * step - p["serve_before_s"])
            if (ended or serve) and stop - start <= p["max_wait_s"]:
                found.append({"from_s": round(float(start), 2), "to_s": round(float(stop), 2), "ended": ended, "serve": serve})
    serves = [r["to_s"] for r in found if r["serve"]]
    for r in found:                                           # the serving side waits on after its own serve
        r["to_s"] = min([r["to_s"], *(t for t in serves if r["from_s"] < t)])
    return sorted(found, key=lambda r: r["from_s"])
