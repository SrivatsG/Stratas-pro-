from __future__ import annotations

import pytest
from sqlalchemy import inspect

from pbapi import models  # noqa: F401
from pbapi.config import load_settings
from pbapi.db import Base, make_engine
from pbapi.migrate import downgrade, upgrade
from pbapi.storage import LocalStorage, artifact_key, match_prefix, source_key


def test_migrations_build_exactly_the_model_schema(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    upgrade(url)
    engine = make_engine(url)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names()) - {"alembic_version"}
    assert tables == set(Base.metadata.tables)
    for name, table in Base.metadata.tables.items():
        migrated = {c["name"]: c for c in inspector.get_columns(name)}
        assert set(migrated) == {c.name for c in table.columns}, name
        for column in table.columns:
            assert bool(migrated[column.name]["nullable"]) == bool(column.nullable), f"{name}.{column.name}"
        assert {i["name"] for i in inspector.get_indexes(name)} >= {i.name for i in table.indexes}, name
    engine.dispose()
    upgrade(url)                       # running it again is a no-op
    downgrade(url, "base")
    engine = make_engine(url)
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    engine.dispose()


def test_local_storage_keeps_keys_inside_its_folder(tmp_path):
    settings = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_STORAGE_DIR": str(tmp_path / "s")})
    storage = LocalStorage(settings)
    key = source_key("ws", "m1", "asset", "Final Match.MP4")
    assert key == "workspaces/ws/matches/m1/source/asset.mp4"
    storage.put_bytes(key, b"video")
    storage.put_bytes(artifact_key("ws", "m1", "run", "tracks.jsonl"), b"{}")
    storage.put_bytes(source_key("ws", "m2", "other", "x.mp4"), b"other match")
    assert storage.exists(key) and storage.size(key) == 5 and storage.read_bytes(key) == b"video"
    with pytest.raises(ValueError):
        storage.path("../outside.txt")
    with pytest.raises(ValueError):
        storage.put_bytes("workspaces/../../escape", b"x")
    assert storage.delete_prefix(match_prefix("ws", "m1")) == 2
    assert not storage.exists(key) and storage.exists(source_key("ws", "m2", "other", "x.mp4"))
    assert storage.delete_prefix(match_prefix("ws", "m1")) == 0

    with pytest.raises(ValueError):
        storage.write_stream("workspaces/ws/big.bin", iter([b"x" * 10, b"y" * 10]), limit=15)
    assert not storage.exists("workspaces/ws/big.bin") and not list((tmp_path / "s").rglob("*.part"))

    target = storage.upload_target(key, "asset", "video/mp4")
    assert target["method"] == "PUT" and "/api/v1/uploads/asset?expires=" in target["url"] and target["headers"] == {"Content-Type": "video/mp4"}


def test_unknown_storage_backend_is_rejected(tmp_path):
    from pbapi.storage import make_storage

    settings = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_STORAGE": "ftp"})
    with pytest.raises(RuntimeError, match="unknown PB_STORAGE"):
        make_storage(settings)


def test_simulated_footage_can_be_rendered_and_probed(tmp_path):
    from pbapi.pipeline.video import assess_quality, probe
    from pbapi.simulate import render_video, simulate

    sim = simulate(3, points_to_win=2, best_of=1, gap_s=(1.0, 1.5))
    path = tmp_path / "sample.mp4"
    try:
        info = render_video(sim, path, fps=10, size=(480, 270))
    except RuntimeError:
        pytest.skip("this OpenCV build has no MP4 encoder")
    facts = probe(path)
    assert (facts["width"], facts["height"]) == (480, 270) and abs(facts["frame_count"] - info["frames"]) <= 1
    quality = assess_quality(path)
    assert quality["samples"] > 0 and not quality["flags"]["black_frames"] and not quality["flags"]["camera_cuts"]


def test_s3_storage_hands_out_presigned_links(monkeypatch):
    pytest.importorskip("boto3", reason="needs the s3 extra")
    from urllib.parse import parse_qs, urlparse

    from pbapi.storage import S3Storage

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    settings = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_STORAGE": "s3",
                              "PB_S3_BUCKET": "matches", "PB_S3_ENDPOINT": "http://storage:9000",
                              "PB_S3_PUBLIC_ENDPOINT": "https://files.example.test", "PB_URL_TTL_SECONDS": "900"})
    storage = S3Storage(settings)
    key = source_key("ws", "m1", "asset", "match.mp4")
    target = storage.upload_target(key, "asset", "video/mp4")
    url = urlparse(target["url"])
    query = parse_qs(url.query)
    # the browser is sent to the public endpoint, straight to the object, with a short-lived signature
    assert target["method"] == "PUT" and url.netloc == "files.example.test" and url.path == f"/matches/{key}"
    assert query["X-Amz-Expires"] == ["900"] and "X-Amz-Signature" in query and target["headers"] == {"Content-Type": "video/mp4"}
    assert "test-secret-key" not in target["url"]
    media = urlparse(storage.media_url(key, "asset"))
    assert media.netloc == "files.example.test" and "X-Amz-Signature" in parse_qs(media.query)
    with pytest.raises(RuntimeError, match="PB_S3_BUCKET"):
        S3Storage(settings.with_(s3_bucket=""))


def test_stats_command_numbers(app, coach, worker, tmp_path):
    from conftest import write_video
    from pbapi.monitoring import collect

    match = coach.new_match()
    coach.upload(match["id"], write_video(tmp_path / "a.mp4"))
    worker.run_once()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"nope" * 50)   # passes the upload check, fails in the worker
    other = coach.new_match(event="Broken")
    coach.upload(other["id"], bad)
    worker.run_once()
    coach.post(f"/matches/{match['id']}/rallies", {"start_ms": 0, "end_ms": 4000, "winner": "us"})
    created = coach.post(f"/matches/{match['id']}/events", {"timestamp_ms": 500, "shot_class": "unknown"}).json()
    coach.patch(f"/events/{created['id']}", {"shot_class": "serve"})
    with app.state.session_factory() as db:
        stats = collect(db)
    # the unreadable file is a failed run, not a failed job: the job did its work and will not be retried
    assert stats["workflow"]["jobs"] == {"queued": 0, "running": 0, "done": 2, "failed": 0}
    assert stats["workflow"]["runs_by_status"] == {"partial": 1, "failed": 1} and stats["workflow"]["failure_rate_pct"] == 50.0
    assert stats["cost"]["compute_seconds_per_video_minute"] > 0 and stats["cost"]["video_storage_gb"] >= 0
    assert stats["model_drift"]["shots"] == 1 and stats["model_drift"]["unknown_share_pct"] == 0.0
    assert stats["user_trust"] == {"matches": 2, "corrections": 1, "corrections_per_corrected_match": 1.0,
                                   "insight_feedback": {"useful": 0, "not_useful": 0}}
