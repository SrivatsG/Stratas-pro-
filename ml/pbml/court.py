"""Court geometry: the 12 labelled landmarks, homography fitting and projection.

Court frame (same as shared/schemas): metres, x across the court (-3.048 .. 3.048, left to
right as seen from the near baseline), y along it (0 at the near baseline .. 13.4112 at the
far baseline), net at y = 6.7056.

Image points are continuous pixel coordinates: the top-left corner of the image is (0, 0)
and the centre of the top-left pixel is (0.5, 0.5).
"""

from __future__ import annotations

import numpy as np

COURT_WIDTH_M = 6.096      # 20 ft
COURT_LENGTH_M = 13.4112   # 44 ft
NET_Y_M = COURT_LENGTH_M / 2
KITCHEN_DEPTH_M = 2.1336   # 7 ft either side of the net

_HALF = COURT_WIDTH_M / 2
_NEAR_KITCHEN = NET_Y_M - KITCHEN_DEPTH_M
_FAR_KITCHEN = NET_Y_M + KITCHEN_DEPTH_M

# Order is part of the annotation contract (ds-court-*): never reorder, only append.
LANDMARKS: list[tuple[str, float, float]] = [
    ("near_left_corner", -_HALF, 0.0),
    ("near_right_corner", _HALF, 0.0),
    ("far_left_corner", -_HALF, COURT_LENGTH_M),
    ("far_right_corner", _HALF, COURT_LENGTH_M),
    ("near_kitchen_left", -_HALF, _NEAR_KITCHEN),
    ("near_kitchen_right", _HALF, _NEAR_KITCHEN),
    ("far_kitchen_left", -_HALF, _FAR_KITCHEN),
    ("far_kitchen_right", _HALF, _FAR_KITCHEN),
    ("near_centre_baseline", 0.0, 0.0),
    ("near_centre_kitchen", 0.0, _NEAR_KITCHEN),
    ("far_centre_kitchen", 0.0, _FAR_KITCHEN),
    ("far_centre_baseline", 0.0, COURT_LENGTH_M),
]
LANDMARK_NAMES = [n for n, _, _ in LANDMARKS]
NUM_LANDMARKS = len(LANDMARKS)
COURT_POINTS = np.array([[x, y] for _, x, y in LANDMARKS], dtype=np.float64)

# Landmark that takes each landmark's place when the image is mirrored left-right.
# Valid for a camera behind a baseline (the image mirror is the court mirror x -> -x).
HFLIP_PERMUTATION = [1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11]

# The same spot when the court is looked at from its other end.
TURNED_ROUND = {"near_left_corner": "far_right_corner", "near_right_corner": "far_left_corner", "near_kitchen_left": "far_kitchen_right",
                "near_kitchen_right": "far_kitchen_left", "near_centre_baseline": "far_centre_baseline", "near_centre_kitchen": "far_centre_kitchen"}
TURNED_ROUND |= {b: a for a, b in TURNED_ROUND.items()}


def project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to an (N, 2) array of points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ np.asarray(h, dtype=np.float64).T
    w = hom[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("point maps to infinity")
    return hom[:, :2] / w


def _dlt_rank_ok(src: np.ndarray, dst: np.ndarray) -> bool:
    """True when the point pairs determine a homography (not all but one on a single line)."""
    def norm(p: np.ndarray) -> np.ndarray:
        c = p.mean(axis=0)
        s = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
        return (p - c) / s if s > 0 else p - c

    a, b = norm(src), norm(dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    sv = np.linalg.svd(np.asarray(rows), compute_uv=False)
    return len(sv) >= 8 and sv[7] / sv[0] > 1e-6


def fit_homography(court_pts: np.ndarray, image_pts: np.ndarray, ransac_px: float = 6.0) -> tuple[np.ndarray, np.ndarray] | None:
    """Court -> image homography from matched points.

    Returns (H, inlier_mask) or None when the points cannot determine one (fewer than 4,
    degenerate layout, or the fit collapses). With more than 4 points RANSAC drops outliers
    further than `ransac_px` from the model.
    """
    import cv2

    src = np.asarray(court_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst):
        raise ValueError("court_pts and image_pts differ in length")
    if len(src) < 4 or not _dlt_rank_ok(src, dst):
        return None
    if len(src) == 4:
        h, mask = cv2.findHomography(src, dst, 0)
    else:
        h, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if h is None or not np.all(np.isfinite(h)) or abs(np.linalg.det(h)) < 1e-12:
        return None
    inliers = np.ones(len(src), dtype=bool) if mask is None else mask.reshape(-1).astype(bool)
    if inliers.sum() < 4 or not _dlt_rank_ok(src[inliers], dst[inliers]):
        return None
    if len(src) > 4:  # least-squares refit on the inliers only
        refit, _ = cv2.findHomography(src[inliers], dst[inliers], 0)
        if refit is not None and np.all(np.isfinite(refit)) and abs(np.linalg.det(refit)) > 1e-12:
            h = refit
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    return h, inliers


def image_to_court(h_court_to_image: np.ndarray, image_pts: np.ndarray) -> np.ndarray:
    """Ground-plane image points (e.g. the bottom centre of a player box) -> court metres."""
    return project(np.linalg.inv(np.asarray(h_court_to_image, dtype=np.float64)), image_pts)
