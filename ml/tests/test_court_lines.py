"""Finding the court from its painted lines, on drawn courts seen by made-up cameras."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pbml import court
from pbml.components import court_lines

W, H = 1280, 720


def camera(x: float, y: float, z: float, look=(0.0, court.NET_Y_M), focal: float = 0.8) -> np.ndarray:
    """Court metres -> pixels for a camera at (x, y, z) metres, looking at a spot on the floor."""
    at = np.array([x, y, z], dtype=float)
    ahead = np.array([*look, 0.0]) - at
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(ahead, right), ahead])
    k = np.array([[focal * W, 0, W / 2], [0, focal * W, H / 2], [0, 0, 1.0]])
    return k @ np.column_stack([r[:, 0], r[:, 1], -r @ at])


def draw(h: np.ndarray, seed: int = 0, lines: bool = True) -> np.ndarray:
    """A floor with a court on it, some clutter that is not a court, two people and noise."""
    rng = np.random.default_rng(seed)
    image = np.full((H, W, 3), (70, 110, 80), np.uint8)
    for _ in range(12):
        a = rng.integers([0, 0], [W, H // 3])
        cv2.line(image, tuple(map(int, a)), tuple(map(int, a + rng.integers(-150, 150, 2))), (200, 200, 190), 2)
    if lines:
        # drawn as 5 cm wide strips on the floor, so far lines are thinner than near ones
        for _, a, b in court_lines.PARTS:
            a, b = np.array(a), np.array(b)
            side = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * 0.03
            strip = court.project(h, np.array([a - side, b - side, b + side, a + side]))
            cv2.fillPoly(image, [np.round(strip * 16).astype(np.int32)], (235, 235, 230), cv2.LINE_AA, shift=4)
    for _ in range(2):
        x, y = rng.integers([200, 250], [W - 200, H - 150])
        cv2.rectangle(image, (int(x), int(y)), (int(x) + 40, int(y) + 110), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return np.clip(image + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)


def miss_m(found: dict, h: np.ndarray) -> float:
    """Mean distance on the floor between the landmarks found and where they really are, whichever end was called near."""
    points = np.array([court.COURT_POINTS[court.LANDMARK_NAMES.index(n)] for n in found["landmarks"]])
    on_floor = court.image_to_court(h, np.array(list(found["landmarks"].values())))
    other_end = np.column_stack([-on_floor[:, 0], court.COURT_LENGTH_M - on_floor[:, 1]])
    return float(min(np.linalg.norm(p - points, axis=1).mean() for p in (on_floor, other_end)))


@pytest.mark.parametrize("where", [(0.5, -6.0, 3.5), (-4.5, -4.5, 4.0), (9.0, 5.0, 5.0)], ids=["behind", "corner", "side"])
def test_the_court_is_found_from_where_people_put_cameras(where):
    h = camera(*where)
    found = court_lines.find_court(draw(h))
    assert found is not None and miss_m(found, h) < 0.15 and len(found["landmarks"]) >= 6


def test_near_is_the_end_closest_to_the_camera():
    h = camera(0.5, -6.0, 3.5)
    found = court_lines.find_court(draw(h))
    x, y = found["landmarks"]["near_centre_kitchen"]
    assert court.image_to_court(h, np.array([[x, y]]))[0] == pytest.approx([0.0, court.NET_Y_M - court.KITCHEN_DEPTH_M], abs=0.2)
    turned = court_lines.turned_round(found["homography"])
    assert court.project(turned, court.COURT_POINTS[:1])[0] == pytest.approx(court.project(found["homography"], court.COURT_POINTS[3:4])[0])


def test_nothing_is_suggested_without_a_court():
    frames = [draw(camera(0.5, -6.0, 3.5), seed, lines=False) for seed in range(4)]
    assert court_lines.agree_on_court(frames) is None
    assert court_lines.agree_on_court([np.zeros((H, W, 3), np.uint8)] * 3) is None


def test_frames_must_agree(monkeypatch):
    h = camera(0.5, -6.0, 3.5)
    other = camera(-4.5, -4.5, 4.0)
    good = {"homography": h, "score": 0.8, "landmarks": {}}
    wrong = {"homography": other, "score": 0.95, "landmarks": {}}
    frames = [np.zeros((H, W, 3), np.uint8)] * 4

    def finds(*results):
        queue = iter(results)
        monkeypatch.setattr(court_lines, "find_court", lambda image, p: next(queue))
        return court_lines.agree_on_court(frames)

    kept = finds(wrong, good, good, good)                # the best-looking find is alone, so it loses
    assert kept["homography"] is h and (kept["agree"], kept["frames"], kept["frame"]) == (3, 4, 1)
    assert finds(wrong, good, None, None) is None
    assert finds(*[{**good, "score": 0.65}] * 4) is None     # they agree, but on a poor fit
