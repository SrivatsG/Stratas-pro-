"""Court calibration from landmark clicks (or model keypoints): homography plus a measured quality."""

from __future__ import annotations

import numpy as np
from pbml import court
from pbml.components import court_lines

GOOD_M, FAIR_M = 0.15, 0.40      # mean landmark error on the court plane
MIN_POINTS_FOR_GOOD = 6          # with only 4 points the fit is exact, so its error cannot be measured


class CalibrationError(ValueError):
    pass


def landmark_definitions() -> list[dict]:
    return [{"name": name, "court_xy_m": [round(x, 4), round(y, 4)], "label": name.replace("_", " ")} for name, x, y in court.LANDMARKS]


def fit(landmarks: dict[str, list[float]], width: int, height: int) -> dict:
    """Fit court -> image from named landmarks. Raises CalibrationError when no usable fit exists."""
    unknown = [name for name in landmarks if name not in court.LANDMARK_NAMES]
    if unknown:
        raise CalibrationError(f"Unknown landmark names: {', '.join(sorted(unknown))}")
    names = [n for n in court.LANDMARK_NAMES if n in landmarks]
    if len(names) < 4:
        raise CalibrationError("Mark at least 4 court landmarks (6 or more gives a measurable quality).")
    image_pts = np.array([landmarks[n] for n in names], dtype=np.float64)
    if image_pts.shape != (len(names), 2) or not np.all(np.isfinite(image_pts)):
        raise CalibrationError("Each landmark needs an [x, y] position in image pixels.")
    if np.any(image_pts < -0.25 * max(width, height)) or np.any(image_pts[:, 0] > 1.25 * width) or np.any(image_pts[:, 1] > 1.25 * height):
        raise CalibrationError("A landmark is far outside the image.")
    court_pts = np.array([court.COURT_POINTS[court.LANDMARK_NAMES.index(n)] for n in names])
    ransac_px = max(4.0, 0.006 * width)
    got = court.fit_homography(court_pts, image_pts, ransac_px=ransac_px)
    if got is None:
        raise CalibrationError("These points do not define the court plane. Check for a misplaced or mislabelled landmark; "
                               "the points must not all lie on one line.")
    h, inliers = got
    try:
        reprojected = court.project(h, court_pts)
        on_court = court.image_to_court(h, image_pts)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise CalibrationError("The fitted court plane is degenerate. Re-mark the landmarks.") from exc
    px = np.linalg.norm(reprojected - image_pts, axis=1)
    metres = np.linalg.norm(on_court - court_pts, axis=1)
    mean_m = float(metres.mean())
    outliers = [names[i] for i in range(len(names)) if not inliers[i]]
    if len(names) < MIN_POINTS_FOR_GOOD:
        quality = "fair"   # exact or nearly exact fit: usable, but unverified
    elif mean_m <= GOOD_M and not outliers:
        quality = "good"
    elif mean_m <= FAIR_M:
        quality = "fair"
    else:
        quality = "poor"
    notes = []
    if len(names) < MIN_POINTS_FOR_GOOD:
        notes.append("Fewer than 6 landmarks: the fit cannot be checked against extra points. Add more for a measured quality.")
    if outliers:
        notes.append("Landmarks that disagree with the rest: " + ", ".join(o.replace("_", " ") for o in outliers) + ".")
    return {
        "homography": [[float(v) for v in row] for row in h], "n_points": len(names), "mean_px": round(float(px.mean()), 2),
        "max_px": round(float(px.max()), 2), "mean_m": round(mean_m, 3), "quality": quality, "outliers": outliers, "notes": notes,
        "per_landmark": {n: {"px": round(float(px[i]), 2), "m": round(float(metres[i]), 3)} for i, n in enumerate(names)},
    }


def suggestion(match, found: dict | None) -> dict | None:
    """The court the last run found from its painted lines, for a coach to check.

    When only one side of the net was filmed, that side is "near", so the court is turned round if more of its far half shows."""
    if not found or match.camera_unsteady:
        return None
    landmarks, homography = found["landmarks"], found["homography"]
    near, far = (sum(name.startswith(side) for name in landmarks) for side in ("near_", "far_"))
    if match.view == "one_side" and far > near:
        landmarks = {court.TURNED_ROUND[name]: at for name, at in landmarks.items()}
        homography = court_lines.turned_round(np.asarray(homography)).tolist()
    return {"landmarks": landmarks, "lines": court_lines_image(homography), "image_width": found["image_width"],
            "image_height": found["image_height"], "frame_ms": found["frame_ms"], "agree": found["agree"], "frames": found["frames"]}


def court_lines_image(homography: list, samples: int = 2) -> list[list[list[float]]]:
    """Court lines projected into the image, as polylines, for drawing the calibration overlay."""
    h = np.asarray(homography, dtype=np.float64)
    half, length, net = court.COURT_WIDTH_M / 2, court.COURT_LENGTH_M, court.NET_Y_M
    near_k, far_k = net - court.KITCHEN_DEPTH_M, net + court.KITCHEN_DEPTH_M
    segments = [
        ((-half, 0), (half, 0)), ((half, 0), (half, length)), ((half, length), (-half, length)), ((-half, length), (-half, 0)),
        ((-half, near_k), (half, near_k)), ((-half, far_k), (half, far_k)), ((-half, net), (half, net)),
        ((0, 0), (0, near_k)), ((0, far_k), (0, length)),
    ]
    lines = []
    for a, b in segments:
        pts = np.linspace(a, b, samples)
        try:
            lines.append([[round(float(x), 2), round(float(y), 2)] for x, y in court.project(h, pts)])
        except ValueError:
            continue
    return lines
