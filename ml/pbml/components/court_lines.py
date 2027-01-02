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


# ---------- courts that could be there ----------

def _quad_homographies(quads: np.ndarray) -> np.ndarray:
    """Unit square (0,0) (1,0) (1,1) (0,1) -> each quad (n, 4, 2), as (n, 3, 3)."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = (quads[:, i].T for i in range(4))
    dx1, dx2, dx3 = x1 - x2, x3 - x2, x0 - x1 + x2 - x3
    dy1, dy2, dy3 = y1 - y2, y3 - y2, y0 - y1 + y2 - y3
    det = dx1 * dy2 - dx2 * dy1
    with np.errstate(divide="ignore", invalid="ignore"):
        g, h = (dx3 * dy2 - dx2 * dy3) / det, (dx1 * dy3 - dx3 * dy1) / det
    return np.stack([x1 - x0 + g * x1, x3 - x0 + h * x3, x0, y1 - y0 + g * y1, y3 - y0 + h * y3, y0, g, h, np.ones_like(g)], axis=1).reshape(-1, 3, 3)


def _project(hs: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, m, 2) picture positions of (m, 2) court points under each (n, 3, 3), and the depths (n, m)."""
    hom = np.einsum("nij,mj->nmi", hs, np.column_stack([pts, np.ones(len(pts))]))
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[..., :2] / hom[..., 2:], hom[..., 2]


def _believable(hs: np.ndarray, width: int, height: int, p: dict) -> np.ndarray:
    """Could a real camera above the floor, with square pixels and its centre mid-picture, see the court like this?"""
    shift = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]])
    hs = shift @ hs
    a, b = hs[:, :, 0], hs[:, :, 1]
    best = np.full(len(hs), np.inf)
    for f in np.geomspace(*p["focal"], 18) * max(width, height):
        scale = np.array([1 / f, 1 / f, 1.0])
        u, v = a * scale, b * scale
        nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            best = np.fmin(best, np.hypot((u * v).sum(axis=1) / (nu * nv), np.log(nu / nv)))
    return best <= p["max_skew"]


CORNERS = np.array([(-HALF, 0.0), (HALF, 0.0), (HALF, LENGTH), (-HALF, LENGTH)])


def _possible(hs: np.ndarray, width: int, height: int, p: dict) -> np.ndarray:
    """A whole court in front of a real camera: all corners ahead of it, seen from above, not folded or squashed to a line."""
    at, depth = _project(hs, CORNERS)
    edge = np.roll(at, -1, axis=1) - at
    turn = edge[:, :, 0] * np.roll(edge, -1, axis=1)[:, :, 1] - edge[:, :, 1] * np.roll(edge, -1, axis=1)[:, :, 0]
    ok = np.isfinite(hs).all(axis=(1, 2)) & np.isfinite(at).all(axis=(1, 2)) & ((depth > 0).all(axis=1) | (depth < 0).all(axis=1))
    ok &= (np.abs(np.nan_to_num(at, nan=1e9) - [width / 2, height / 2]) < 6.0 * max(width, height)).all(axis=(1, 2))
    ok &= (turn < 0).all(axis=1) & (np.linalg.norm(edge, axis=2) >= p["min_side_px"]).all(axis=1)
    ok[ok] = _believable(hs[ok], width, height, p)
    return ok


def _candidates(lines: np.ndarray, width: int, height: int, p: dict) -> np.ndarray:
    """Court -> picture for every pair of crossing line pairs that a real camera could see as a court."""
    pairs = np.array(list(combinations(range(len(lines)), 2)))
    if not len(pairs):
        return np.zeros((0, 3, 3))
    a, b = np.meshgrid(np.arange(len(pairs)), np.arange(len(pairs)), indexing="ij")
    a, b = a.ravel(), b.ravel()
    along, across = pairs[a], pairs[b]
    ok = (along[:, :1] != across).all(axis=1) & (along[:, 1:] != across).all(axis=1)
    along, across = along[ok], across[ok]

    def meet(i, j):
        v = np.cross(lines[i], lines[j])
        with np.errstate(divide="ignore", invalid="ignore"):
            return v[:, :2] / v[:, 2:]

    quads = np.stack([meet(along[:, 0], across[:, 0]), meet(along[:, 1], across[:, 0]), meet(along[:, 1], across[:, 1]), meet(along[:, 0], across[:, 1])], axis=1)
    big = 3.0 * max(width, height)
    ok = np.isfinite(quads).all(axis=(1, 2)) & (np.abs(quads - [width / 2, height / 2]) < big).all(axis=(1, 2))
    sides = np.linalg.norm(quads - np.roll(quads, 1, axis=1), axis=2)
    edge = np.roll(quads, -1, axis=1) - quads
    turn = edge[:, :, 0] * np.roll(edge, -1, axis=1)[:, :, 1] - edge[:, :, 1] * np.roll(edge, -1, axis=1)[:, :, 0]
    ok &= (sides >= p["min_side_px"]).all(axis=1) & ((turn > 0).all(axis=1) | (turn < 0).all(axis=1))
    quads, turn = quads[ok], turn[ok]
    # seen from above, going round left-near, right-near, right-far, left-far turns one way only; otherwise swap the two lines along
    swap = turn[:, 0] > 0
    quads[swap] = quads[swap][:, [1, 0, 3, 2]]
    base = _quad_homographies(quads)
    out = []
    ys = (0.0, *KITCHENS, LENGTH)
    for x0, x1 in ((-HALF, HALF), (-HALF, 0.0), (0.0, HALF)):
        for y0, y1 in combinations(ys, 2):
            to_unit = np.array([[1 / (x1 - x0), 0, -x0 / (x1 - x0)], [0, 1 / (y1 - y0), -y0 / (y1 - y0)], [0, 0, 1]])
            hs = base @ to_unit
            out.append(hs[_possible(hs, width, height, p)])
    return np.concatenate(out)


# ---------- how well a court fits ----------

class _Evidence:
    """Distance to the nearest found line piece running the same way, looked up per direction."""

    BINS = 18

    def __init__(self, segments: np.ndarray, width: int, height: int):
        import cv2

        self.width, self.height = width, height
        angle = np.degrees(np.arctan2(segments[:, 3] - segments[:, 1], segments[:, 2] - segments[:, 0])) % 180
        maps = []
        for k in range(self.BINS):
            away = np.abs((angle - (k + 0.5) * 180 / self.BINS + 90) % 180 - 90)
            canvas = np.full((height, width), 255, np.uint8)
            for s in segments[away <= 12]:
                cv2.line(canvas, *(tuple(int(round(v)) for v in q) for q in (s[:2], s[2:])), 0, 1)
            maps.append(cv2.distanceTransform(canvas, cv2.DIST_L2, 3) if (canvas == 0).any() else np.full((height, width), 999, np.float32))
        self.maps = np.stack(maps)

    def distance(self, at: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distances, in the picture?) for positions (..., 2) on lines running along `direction` (..., 2)."""
        finite = np.isfinite(at).all(axis=-1) & np.isfinite(direction).all(axis=-1)
        x, y = (np.where(finite, at[..., i], -1).clip(-10, 99_999).round().astype(int) for i in (0, 1))
        inside = finite & (x >= 2) & (y >= 2) & (x < self.width - 2) & (y < self.height - 2)
        k = (np.degrees(np.arctan2(np.where(finite, direction[..., 1], 0), np.where(finite, direction[..., 0], 1))) % 180 / (180 / self.BINS)).astype(int) % self.BINS
        out = np.full(x.shape, np.inf)
        out[inside] = self.maps[k[inside], y[inside], x[inside]]
        return out, inside


def _samples(a, b, step: float) -> np.ndarray:
    n = max(3, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
    return np.linspace(a, b, n + 2)[1:-1]


def _score(hs: np.ndarray, seen: _Evidence, p: dict, step: float = 0.4, detail: bool = False):
    """0..1 per court: the share of its visible lines lying on found lines, less the lines found where a court has none."""
    found, size = [], []
    for _, a, b in PARTS:
        at, _ = _project(hs, _samples(a, b, step))
        ends, _ = _project(hs, np.array([a, b]))
        away, inside = seen.distance(at, np.gradient(at, axis=1))
        hit = (away <= p["hit_px"]) & inside
        n = inside.sum(axis=1)
        enough = inside.mean(axis=1) >= 0.15
        found.append(np.where(enough, hit.sum(axis=1) / np.maximum(n, 1), np.nan))
        long = np.nan_to_num(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1), posinf=0) * inside.mean(axis=1)
        size.append(np.sqrt(np.minimum(long, seen.width)) * enough)
    found, size = np.stack(found, axis=1), np.stack(size, axis=1)
    share = np.nansum(found * size, axis=1) / np.maximum(size.sum(axis=1), 1e-9)
    extra, tried = np.zeros(len(hs)), np.zeros(len(hs))
    for a, b in EMPTY:
        at, _ = _project(hs, _samples(a, b, step))
        away, inside = seen.distance(at, np.gradient(at, axis=1))
        extra += ((away <= p["hit_px"]) & inside).sum(axis=1)
        tried += inside.sum(axis=1)
    visible = (size > 0).sum(axis=1)
    score = share - 0.35 * extra / np.maximum(tried, 1) - 0.06 * np.maximum(0, 7 - visible)
    return (score, found) if detail else score


def _refine(h: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Move the court by a few pixels so that its lines run through the middle of the found ones."""
    mid = segs.reshape(-1, 2, 2).mean(axis=1)
    d = segs[:, 2:] - segs[:, :2]
    length = np.hypot(*d.T)
    d = d / length[:, None]
    for reach in (6.0, 4.0, 3.0):
        model_lines, rows = [], []
        for _, a, b in PARTS:
            ends, _ = _project(h[None], np.array([a, b]))
            p0, p1 = ends[0]
            run = p1 - p0
            full = np.hypot(*run)
            if not np.isfinite(full) or full < 5:
                continue
            run = run / full
            normal = np.array([-run[1], run[0]])
            off, pos = (mid - p0) @ normal, (mid - p0) @ run
            close = (np.abs(off) <= reach) & (np.abs(d @ run) > 0.985) & (pos > -length / 2) & (pos < full + length / 2)
            if length[close].sum() < 0.15 * min(full, 200):
                continue
            # court line through (a, b), and the picture points that should lie on it
            line = np.cross([*a, 1.0], [*b, 1.0])
            pts = segs[close].reshape(-1, 2)
            model_lines.append(np.repeat((line / np.hypot(*line[:2]))[None], len(pts), axis=0))
            rows.append(np.column_stack([pts, np.repeat(np.sqrt(length[close]), 2)]))
        if len(rows) < 4:
            return h
        target, data = np.concatenate(model_lines), np.concatenate(rows)
        moved = _fit_lines(h, target, data[:, :2], data[:, 2])
        if moved is None:
            return h
        h = moved
    return h


def _fit_lines(h: np.ndarray, court_lines: np.ndarray, pts: np.ndarray, weight: np.ndarray) -> np.ndarray | None:
    """Court -> picture that puts each picture point on its court line (a few Gauss-Newton steps on pixel distances)."""
    h = h / h[2, 2]
    scale = weight / weight.sum()

    def miss(v):
        m = np.append(v, 1.0).reshape(3, 3)
        try:
            lines = court_lines @ np.linalg.inv(m)               # lines map with the inverse transpose
        except np.linalg.LinAlgError:
            return None
        return ((lines[:, :2] * pts).sum(axis=1) + lines[:, 2]) / np.hypot(*lines[:, :2].T)

    v = h.ravel()[:8].copy()
    for _ in range(8):
        r = miss(v)
        if r is None or not np.isfinite(r).all():
            return None
        steps = np.maximum(np.abs(v), 1e-4) * 1e-5
        jac = []
        for i in range(8):
            w = v.copy()
            w[i] += steps[i]
            moved = miss(w)
            if moved is None:
                return None
            jac.append((moved - r) / steps[i])
        jac = np.array(jac).T
        sw = np.sqrt(scale * np.minimum(1.0, 2.0 / np.maximum(np.abs(r), 1e-9)))[:, None]      # far-off points count for less
        norm = np.linalg.norm(jac * sw, axis=0) + 1e-12
        delta = np.linalg.lstsq(jac * sw / norm, -r * sw[:, 0], rcond=1e-6)[0] / norm
        v += delta
        if np.abs(delta / np.maximum(np.abs(v), 1e-6)).max() < 1e-7:
            break
    out = np.append(v, 1.0).reshape(3, 3)
    return out if np.isfinite(out).all() and abs(np.linalg.det(out)) > 1e-12 else None


def _camera_side_first(h: np.ndarray) -> np.ndarray:
    """Turn the court round so that "near" is the baseline closest to the camera (or, seen straight from above, the lowest, then the leftmost)."""
    at, depth = _project(h[None], np.array([(0.0, 0.0), (0.0, LENGTH)]))
    near, far = np.abs(depth[0])
    (x0, y0), (x1, y1) = at[0]
    if abs(near - far) > 0.05 * max(near, far):
        turned = near > far
    elif abs(y0 - y1) > 0.5 * abs(x0 - x1):
        turned = y0 < y1
    else:
        turned = x0 > x1
    return turned_round(h) if turned else h


def _measured_landmarks(h: np.ndarray, segments: np.ndarray, p: dict) -> dict[str, np.ndarray]:
    """Where the lines themselves cross in the picture, each line fitted on its own from the pieces found near it.

    Points taken from the fitted court would always agree with it perfectly. These do not know about each other, so the
    error the app measures when a person saves them says something about how well the court really fits."""
    d = segments[:, 2:] - segments[:, :2]
    length = np.hypot(*d.T)
    d = d / length[:, None]
    lines: dict[tuple[str, float], list] = {}
    for _, a, b in PARTS:
        key = ("x", a[0]) if a[0] == b[0] else ("y", a[1])
        ends = _project(h[None], np.array([a, b]))[0][0]
        run = ends[1] - ends[0]
        full = np.hypot(*run)
        if not np.isfinite(full) or full < 5:
            continue
        run = run / full
        normal = np.array([-run[1], run[0]])
        close = (np.abs((segments.reshape(-1, 2, 2) - ends[0]) @ normal).max(axis=1) <= p["hit_px"]) & (np.abs(d @ run) > 0.985)
        pos = (segments.reshape(-1, 2, 2).mean(axis=1) - ends[0]) @ run
        close &= (pos > 0) & (pos < full)
        if length[close].sum() >= p["min_side_px"]:
            lines.setdefault(key, []).append((segments[close], length[close]))
    fitted = {}
    for key, parts in lines.items():
        pts = np.concatenate([s for s, _ in parts]).reshape(-1, 2)
        weight = np.repeat(np.concatenate([w for _, w in parts]), 2)
        centre = np.average(pts, axis=0, weights=weight)
        normal = np.linalg.svd((pts - centre) * np.sqrt(weight)[:, None])[2][-1]
        fitted[key] = np.array([*normal, -normal @ centre])
    out = {}
    for name, x, y in court.LANDMARKS:
        if ("x", x) in fitted and ("y", y) in fitted:
            v = np.cross(fitted[("x", x)], fitted[("y", y)])
            at = v[:2] / v[2] if abs(v[2]) > 1e-9 else np.full(2, np.inf)
            if np.linalg.norm(at - _project(h[None], np.array([[x, y]]))[0][0, 0]) <= 3 * p["hit_px"]:
                out[name] = at
    return out


def turned_round(h: np.ndarray) -> np.ndarray:
    """The same court with its near and far ends swapped."""
    return h @ np.array([[-1.0, 0, 0], [0, -1.0, LENGTH], [0, 0, 1.0]])


def find_court(image_rgb: np.ndarray, params: dict | None = None) -> dict | None:
    """{"homography" (court metres -> pixels of `image_rgb`), "landmarks" {name: [x, y]} measured where two seen lines cross,
    "score" 0..1, "lines_found", "lines_visible"}, or None when no court fits well enough."""
    import cv2

    p = {**DEFAULTS, **(params or {})}
    full_h, full_w = image_rgb.shape[:2]
    scale = min(1.0, p["work_px"] / max(full_w, full_h))
    small = cv2.resize(image_rgb, (round(full_w * scale), round(full_h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image_rgb
    height, width = small.shape[:2]
    segments = find_segments(small, p)
    lines = merge_lines(segments, p["max_lines"])
    if len(lines) < 4:
        return None
    seen = _Evidence(segments, width, height)
    hs = _candidates(lines, width, height, p)
    if not len(hs):
        return None
    score = np.concatenate([_score(part, seen, p, step=0.8) for part in np.array_split(hs, max(1, len(hs) // 4000))])
    order = np.argsort(-score)[:p["refine"] * 4]
    fitted = np.stack([_refine(h, segments) for h in hs[order[:p["refine"]]]])
    fitted = np.concatenate([fitted[_possible(fitted, width, height, p)], hs[order]])       # fitting can pull a wrong court out of shape
    score, found = _score(fitted, seen, p, step=0.2, detail=True)
    at, _ = _project(fitted, CORNERS)
    at = at.clip([0, 0], [width, height])
    area = 0.5 * np.abs((at[..., 0] * np.roll(at[..., 1], -1, axis=1) - np.roll(at[..., 0], -1, axis=1) * at[..., 1]).sum(axis=1)) / (width * height)
    score = np.where(area > 0.01, score, 0)
    if score.max() < p["min_score"]:
        return None
    close = score >= score.max() - p["size_margin"]
    best = int(np.argmax(np.where(close, score + 0.5 * np.minimum(area, 0.5), -1)))
    h = _camera_side_first(np.diag([1 / scale, 1 / scale, 1.0]) @ fitted[best])
    h = h / h[2, 2]
    measured = {name: at / scale for name, at in _measured_landmarks(np.diag([scale, scale, 1.0]) @ h, segments, p).items()}
    measured = {name: at for name, at in measured.items() if (at >= 0).all() and at[0] < full_w and at[1] < full_h}
    if len(measured) < 4:
        return None
    return {"homography": h, "score": round(float(score[best]), 3),
            "landmarks": {name: [round(float(x), 1), round(float(y), 1)] for name, (x, y) in measured.items()},
            "lines_visible": int(np.isfinite(found[best]).sum()), "lines_found": int((np.nan_to_num(found[best]) >= 0.5).sum())}


def _apart(a: np.ndarray, b: np.ndarray, width: int, height: int) -> float:
    """How far apart two courts lie in the picture: mean distance of their visible landmarks, in picture widths."""
    pa, pb = (_project(h[None], court.COURT_POINTS)[0][0] for h in (a, b))
    inside = ((pa >= 0) & (pa < [width, height])).all(axis=1)
    return float(np.linalg.norm(pa - pb, axis=1)[inside].mean()) / max(width, height) if inside.sum() >= 4 else np.inf


def agree_on_court(frames: list[np.ndarray], params: dict | None = None) -> dict | None:
    """The court that most of the frames show in the same place (a camera that stands still), or None.

    Players and shadows can hide the lines or look like some, but not the same way at different moments, so one
    wrong find does not get through. Same result as `find_court`, plus "frame" (index into `frames`), "agree" and "frames"."""
    p = {**DEFAULTS, **(params or {})}
    pictures = list(frames)
    if len(frames) >= 5:
        pictures.append(np.median(np.stack(frames), axis=0).astype(np.uint8))       # the players mostly vanish from this one
    finds = [find_court(picture, p) for picture in pictures]
    height, width = pictures[0].shape[:2]
    best: list[int] = []
    for i, one in enumerate(finds):
        if one is None:
            continue
        group = [j for j, other in enumerate(finds) if other is not None
                 and (i == j or _apart(one["homography"], other["homography"], width, height) <= p["agree_px"])]
        if (len(group), one["score"]) > (len(best), finds[best[0]]["score"] if best else 0):
            best = [i, *(j for j in group if j != i)]
    if len(best) < max(2, p["min_agree"] * len(pictures)):
        return None
    top = max(best, key=lambda j: finds[j]["score"])
    if finds[top]["score"] < p["min_best_score"]:
        return None
    shown = top if top < len(frames) else max((j for j in best if j < len(frames)), key=lambda j: finds[j]["score"], default=0)
    return {**finds[top], "frame": shown, "agree": len(best), "frames": len(pictures)}
