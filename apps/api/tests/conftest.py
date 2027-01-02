from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pbapi.config import load_settings
from pbapi.main import create_app
from pbapi.pipeline.perception import skipped
from pbapi.simulate import IMAGE_H, IMAGE_W, landmarks_px, simulate
from pbapi.worker import Worker

PASSWORD = "a-long-test-password"


class FakePerception:
    """Stands in for the ML pipeline: returns whatever the test put in `result`, or raises `error`."""

    def __init__(self) -> None:
        self.result: dict | None = None
        self.error: Exception | None = None
        self.calls = 0
        self.homographies: list = []
        self.max_players: list = []
        self.windows: list = []
        self.waits: list = []
        self.singles: list = []

    def __call__(self, video_path: Path, *, models_file, homography, out_dir, device, progress, max_players=None, window=None,
                 wait_for_court=False, singles=False) -> dict:
        self.calls += 1
        self.homographies.append(homography)
        self.max_players.append(max_players)
        self.windows.append(window)
        self.waits.append(wait_for_court)
        self.singles.append(singles)
        progress("players", 0.5)
        if self.error is not None:
            raise self.error
        return self.result if self.result is not None else skipped("no models in this test")


def perception_result(n_tracks: int = 4, rallies: list | None = None, events: list | None = None) -> dict:
    out = skipped("not configured")
    out["video"] = {"fps": 10.0, "frame_count": 60, "width": 320, "height": 240}
    out["stages"]["players"] = {"status": "done", "detail": f"{n_tracks} tracks", "seconds": 0.1, "model_version": "fake-detector-1"}
    out["tracks"] = [{"track_id": str(i + 1), "model_version": "fake-detector-1",
                      "points": [[t, 10 + 60 * i, 100, 40 + 60 * i, 200, 0.9] for t in range(0, 6000, 100)]} for i in range(n_tracks)]
    if rallies is not None:
        out["stages"]["rallies"] = {"status": "done", "detail": "", "seconds": 0.1, "model_version": "fake-rally-1"}
        out["rallies"] = rallies
    if events is not None:
        out["stages"]["shots"] = {"status": "done", "detail": "", "seconds": 0.1, "model_version": "fake-shot-1"}
        out["events"] = events
    return out


def write_video(path: Path, seconds: float = 6.0, fps: int = 10, size: tuple[int, int] = (320, 240), black: bool = False) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), "OpenCV could not open a video writer"
    rng = np.random.default_rng(0)
    base = rng.integers(60, 200, (size[1], size[0], 3), dtype=np.uint8)
    for i in range(int(seconds * fps)):
        frame = np.zeros_like(base) if black else base.copy()
        if not black:
            cv2.circle(frame, (20 + 3 * i, 120), 12, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def perception() -> FakePerception:
    return FakePerception()


@pytest.fixture()
def app(tmp_path, perception):
    settings = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "test-secret-key-test-secret-key-0123456789", "PB_DATABASE_URL": "sqlite://",
                              "PB_STORAGE_DIR": str(tmp_path / "storage"), "PB_WORK_DIR": str(tmp_path / "work"), "PB_INLINE_WORKER": "0",
                              "PB_PUBLIC_URL": "http://testserver"})
    return create_app(settings, perception=perception, create_tables=True)


@pytest.fixture()
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def worker(app) -> Worker:
    return Worker(app.state.worker_context, worker_id="test-worker")


class Session:
    """A signed-in user and their first workspace."""

    def __init__(self, client: TestClient, email: str, name: str = "Coach"):
        r = client.post("/api/v1/auth/register", json={"email": email, "name": name, "password": PASSWORD})
        assert r.status_code == 201, r.text
        body = r.json()
        self.client, self.token, self.user = client, body["token"], body["user"]
        self.ws = body["workspaces"][0]["id"]
        self.headers = {"Authorization": f"Bearer {self.token}"}

    def get(self, path: str, **kw):
        return self.client.get("/api/v1" + path, headers=self.headers, **kw)

    def post(self, path: str, json=None, **kw):
        return self.client.post("/api/v1" + path, headers=self.headers, json=json, **kw)

    def patch(self, path: str, json=None):
        return self.client.patch("/api/v1" + path, headers=self.headers, json=json)

    def put(self, path: str, json=None):
        return self.client.put("/api/v1" + path, headers=self.headers, json=json)

    def delete(self, path: str, json=None):
        return self.client.request("DELETE", "/api/v1" + path, headers=self.headers, json=json)

    def new_match(self, **over) -> dict:
        body = {"event": "Club night", "date": "2026-11-01", "format": "doubles", "team_us": [{"name": "Ana Lim"}, {"name": "Ben Roy"}],
                "team_them": [{"name": "Cy Dale"}, {"name": "Di Fox"}], "rights_confirmed": True} | over
        r = self.post(f"/workspaces/{self.ws}/matches", body)
        assert r.status_code == 201, r.text
        return r.json()

    def upload(self, match_id: str, path: Path) -> dict:
        r = self.post(f"/matches/{match_id}/upload", {"filename": path.name, "content_type": "video/mp4", "size_bytes": path.stat().st_size})
        assert r.status_code == 201, r.text
        target = r.json()
        url = target["upload"]["url"].replace("http://testserver", "")
        put = self.client.put(url, content=path.read_bytes(), headers=target["upload"]["headers"])
        assert put.status_code == 204, put.text
        done = self.post(f"/assets/{target['asset']['id']}/complete")
        assert done.status_code == 200, done.text
        return target["asset"]


@pytest.fixture()
def coach(client) -> Session:
    return Session(client, "coach@example.test")


@pytest.fixture()
def video(tmp_path) -> Path:
    return write_video(tmp_path / "clip.mp4")


@pytest.fixture()
def sim_match(app, coach) -> str:
    """A simulated match stored the way the pipeline stores one. Returns the match id."""
    from pbapi.models import Player
    from pbapi.seed import insert_sim_match

    with app.state.session_factory() as db:
        people = [Player(workspace_id=coach.ws, name=n, is_own=i < 2) for i, n in enumerate(["Ana Lim", "Ben Roy", "Cy Dale", "Di Fox"])]
        db.add_all(people)
        db.flush()
        match = insert_sim_match(db, coach.ws, coach.user["id"], simulate(5, points_to_win=7, best_of=1, gap_s=(4.0, 6.0)),
                                 event="Sim", date="2026-10-01", us=people[:2], them=people[2:], seed=5)
        db.commit()
        return match.id


@pytest.fixture()
def calibration_body() -> dict:
    return {"landmarks": landmarks_px(), "image_width": IMAGE_W, "image_height": IMAGE_H, "frame_ms": 0}
