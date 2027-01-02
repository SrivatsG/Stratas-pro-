"""Finds the court from its painted lines, without a trained model, as a suggestion for a person to check.

Every pickleball court has the same lines at the same distances, and a camera can only look at them in
ways real cameras do. So this picks out thin bright lines in the picture, tries each way two crossing
pairs of them could be two sidelines (or a sideline and the centre line) and two of the lines across the
court, drops the camera positions that cannot exist, and keeps the court whose lines all lie on lines
that were found. The best ones are then moved by a few pixels until they fit as closely as possible.

Limits: the lines must be lighter than the floor and mostly in view, and straight (a strong fisheye bends
them). On a floor with several sports or several courts it prefers the biggest court that fits. It says how
much of the court it could match; it does not know whether the match is played on that court.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .. import court

VERSION = "court-lines-0.1"
HALF, LENGTH = court.COURT_WIDTH_M / 2, court.COURT_LENGTH_M
KITCHENS = (court.NET_Y_M - court.KITCHEN_DEPTH_M, court.NET_Y_M + court.KITCHEN_DEPTH_M)
DEFAULTS = {
    "work_px": 1280,           # the picture is made this big (longest side) first
    "widths_px": (3, 5, 8),    # a line is brighter than what lies this far to both sides of it
    "min_ridge": 8.0,          # by at least this much (lightness, 0-255)
    "min_segment_px": 18,
    "max_lines": 34,           # the longest lines are tried
    "hit_px": 3.5,             # a court line counts as found within this distance
    "focal": (0.45, 6.0),      # believable focal lengths, in picture widths
    "max_skew": 0.16,          # how far from square the court may look to such a camera
    "min_side_px": 40,
    "refine": 60,              # this many of the best courts are fitted closely
    "min_score": 0.62,         # below this nothing is suggested
    "min_best_score": 0.70,    # over several frames: the best of the agreeing ones must reach this
    "min_agree": 0.5,          # and at least this share of the frames must show the same court
    "agree_px": 0.012,         # the same court: its lines are this close on average, in picture widths
    "size_margin": 0.07,       # of courts that fit about equally well, the biggest in the picture wins
}
# the painted lines: (name, from, to) in court metres; the net is not one of them
PARTS = [("near baseline", (-HALF, 0.0), (HALF, 0.0)), ("far baseline", (-HALF, LENGTH), (HALF, LENGTH)),
         ("near kitchen line", (-HALF, KITCHENS[0]), (HALF, KITCHENS[0])), ("far kitchen line", (-HALF, KITCHENS[1]), (HALF, KITCHENS[1])),
         ("left sideline, near", (-HALF, 0.0), (-HALF, court.NET_Y_M)), ("left sideline, far", (-HALF, court.NET_Y_M), (-HALF, LENGTH)),
         ("right sideline, near", (HALF, 0.0), (HALF, court.NET_Y_M)), ("right sideline, far", (HALF, court.NET_Y_M), (HALF, LENGTH)),
         ("near centre line", (0.0, 0.0), (0.0, KITCHENS[0])), ("far centre line", (0.0, KITCHENS[1]), (0.0, LENGTH))]
# where a court has no line: the centre of the kitchen and just past the ends of the lines
EMPTY = [((0.0, KITCHENS[0] + 0.4), (0.0, KITCHENS[1] - 0.4)),
         *(((x, y), (x, y + d)) for x in (-HALF, HALF) for y, d in ((-0.3, -1.2), (LENGTH + 0.3, 1.2))),
         *(((x, y), (x + d, y)) for y in (0.0, *KITCHENS, LENGTH) for x, d in ((-HALF - 0.3, -1.2), (HALF + 0.3, 1.2)))]


# ---------- lines in the picture ----------

def _ridge(image_rgb: np.ndarray, widths: tuple[int, ...]) -> np.ndarray:
    """How much lighter each pixel is than both its sides, over a few line widths and four directions."""
    import cv2

    light = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    light = cv2.GaussianBlur(light, (0, 0), 0.8)
    size = (light.shape[1], light.shape[0])
    best = np.zeros_like(light)
    for w in widths:
        for dx, dy in ((1, 0), (0, 1), (0.707, 0.707), (0.707, -0.707)):
            sides = [cv2.warpAffine(light, np.float32([[1, 0, s * dx * w], [0, 1, s * dy * w]]), size, borderMode=cv2.BORDER_REPLICATE)
                     for s in (-1, 1)]
            best = np.maximum(best, light - np.maximum(*sides) - 0.25 * np.abs(sides[0] - sides[1]))
    return best


def find_segments(image_rgb: np.ndarray, p: dict) -> np.ndarray:
    """(n, 4) straight pieces of thin light lines: x1, y1, x2, y2."""
    import cv2

    ridge = _ridge(image_rgb, p["widths_px"])
    ridge[ridge < p["min_ridge"]] = 0
    picture = cv2.GaussianBlur(np.clip(ridge * 8, 0, 255).astype(np.uint8), (0, 0), 0.8)
    found = cv2.createLineSegmentDetector(0).detect(picture)[0]
    if found is None:
        return np.zeros((0, 4))
    found = np.asarray(found, dtype=np.float64).reshape(-1, 4)
    return found[np.hypot(found[:, 2] - found[:, 0], found[:, 3] - found[:, 1]) >= p["min_segment_px"]]


def merge_lines(segments: np.ndarray, count: int) -> np.ndarray:
    """The `count` best-supported straight lines through the segments, as (n, 3) a*x + b*y + c = 0, a unit normal."""
    if not len(segments):
        return np.zeros((0, 3))
    d = segments[:, 2:] - segments[:, :2]
    length = np.hypot(*d.T)
    left = np.ones(len(segments), dtype=bool)
    ends = segments.reshape(-1, 2, 2)
    lines = []
    for _ in range(count):
        if not left.any():
            break
        i = int(np.argmax(np.where(left, length, 0)))
        normal = np.array([-d[i, 1], d[i, 0]]) / length[i]
        offset = -normal @ ends[i].mean(axis=0)
        for reach in (4.0, 3.5):                                  # the two edges of a painted line, and its broken pieces
            near = np.abs(ends @ normal + offset).max(axis=1) <= reach
            pts = ends[near & left].reshape(-1, 2)
            weight = np.repeat(length[near & left], 2)
            if len(pts) < 2:
                break
            centre = np.average(pts, axis=0, weights=weight)
            normal = np.linalg.svd((pts - centre) * np.sqrt(weight)[:, None])[2][-1]
            offset = -normal @ centre
        taken = near & left
        taken[i] = True
        lines.append((*normal, offset, length[taken].sum()))
        left &= ~taken
    lines = np.array(sorted(lines, key=lambda v: -v[3]))
    return lines[:, :3]
