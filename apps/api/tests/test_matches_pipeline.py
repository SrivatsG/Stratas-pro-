from __future__ import annotations

import time
from datetime import timedelta

from sqlalchemy import select, update

from conftest import Session, perception_result, write_video
from pbapi import jobs
from pbapi.db import utcnow
from pbapi.models import Asset, AuditLog, Event, Job, Match, ProcessingRun, Rally, Track
from pbapi.security import signed_query


def test_match_needs_rights_confirmation(coach):
    body = {"team_us": [{"name": "A One"}, {"name": "B Two"}], "team_them": [{"name": "C Three"}, {"name": "D Four"}]}
    r = coach.post(f"/workspaces/{coach.ws}/matches", body)
    assert r.status_code == 422 and "permission" in r.json()["detail"]
    assert coach.post(f"/workspaces/{coach.ws}/matches", body | {"rights_confirmed": True}).status_code == 201
    # doubles needs two players a side, singles one
    assert coach.post(f"/workspaces/{coach.ws}/matches", body | {"rights_confirmed": True, "format": "singles"}).status_code == 422
    assert coach.post(f"/workspaces/{coach.ws}/matches", {"format": "singles", "team_us": [{"name": "A One"}], "team_them": [{"name": "C Three"}],
                                                          "rights_confirmed": True}).status_code == 201


def test_match_metadata_edit_keeps_history(coach):
    match = coach.new_match()
    assert match["status"] == "draft" and match["title"] == {"us": "Lim / Roy", "them": "Dale / Fox"}
    r = coach.patch(f"/matches/{match['id']}", {"event": "Final", "score": [{"us": 11, "them": 8}, {"us": 11, "them": 9}],
                                                "team_them": [{"name": "Cy Dale"}, {"name": "Eve Hall"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["event"] == "Final" and body["result"] == {"us": 2, "them": 0} and body["title"]["them"] == "Dale / Hall"
    history = coach.get(f"/matches/{match['id']}/history").json()
    edit = next(h for h in history if h["action"] == "match.updated")
    assert edit["actor"] == "Coach" and edit["detail"]["changed"]["event"] == {"from": "Club night", "to": "Final"}
    assert edit["detail"]["changed"]["team_them[1]"] == {"from": "Di Fox", "to": "Eve Hall"}
    assert any(h["action"] == "match.created" for h in history)
    assert coach.patch(f"/matches/{match['id']}", {"date": "tomorrow"}).status_code == 422
    # roster players were created once and reused by name
    names = [p["name"] for p in coach.get(f"/workspaces/{coach.ws}/players").json()]
    assert sorted(names) == ["Ana Lim", "Ben Roy", "Cy Dale", "Di Fox", "Eve Hall"]


def test_upload_to_partial_result(coach, worker, video, app):
    match = coach.new_match()
    assert coach.post(f"/matches/{match['id']}/upload", {"filename": "notes.txt", "size_bytes": 10}).status_code == 422
    assert coach.post(f"/matches/{match['id']}/upload", {"filename": "big.mp4", "size_bytes": 10 ** 12}).status_code == 413
    asset = coach.upload(match["id"], video)

    status = coach.get(f"/matches/{match['id']}/status").json()
    assert status["status"] == "queued" and status["run"]["status"] == "queued"
    assert worker.run_once() is True
    assert worker.run_once() is False

    status = coach.get(f"/matches/{match['id']}/status").json()
    assert status["status"] == "partial", status
    assert "by hand" in status["status_detail"]
    stages = status["run"]["stages"]
    assert stages["ingest"]["status"] == "done" and stages["quality"]["status"] == "done" and stages["analytics"]["status"] == "done"
    assert stages["players"]["status"] == "skipped"

    detail = coach.get(f"/matches/{match['id']}").json()
    assert detail["asset"]["status"] == "validated" and detail["asset"]["width"] == 320 and detail["asset"]["fps"] == 10.0
    assert len(detail["asset"]["sha256"]) == 64 and detail["asset"]["duration_ms"] == 6000
    run = coach.get(f"/matches/{match['id']}/runs").json()[0]
    manifest = run["manifest"]
    assert manifest["input"]["sha256"] == detail["asset"]["sha256"] and manifest["pipeline_version"] and manifest["metric_version"]
    assert run["config_hash"] and run["input_sha256"] == detail["asset"]["sha256"]
    # the original is immutable: no second upload
    assert coach.post(f"/matches/{match['id']}/upload", {"filename": "again.mp4", "size_bytes": 10}).status_code == 409
    assert asset["id"] == detail["asset"]["id"]
    # completing twice does not queue a second run
    assert coach.post(f"/assets/{asset['id']}/complete").status_code == 200
    assert len(coach.get(f"/matches/{match['id']}/runs").json()) == 1


def test_media_link_is_signed_and_supports_ranges(coach, worker, video, client, app):
    match = coach.new_match()
    coach.upload(match["id"], video)
    worker.run_once()
    url = coach.get(f"/matches/{match['id']}/video").json()["url"].replace("http://testserver", "")
    data = video.read_bytes()
    full = client.get(url)
    assert full.status_code == 200 and full.content == data and full.headers["accept-ranges"] == "bytes"
    part = client.get(url, headers={"Range": "bytes=10-19"})
    assert part.status_code == 206 and part.content == data[10:20] and part.headers["content-range"] == f"bytes 10-19/{len(data)}"
    tail = client.get(url, headers={"Range": "bytes=-5"})
    assert tail.status_code == 206 and tail.content == data[-5:]
    assert client.get(url, headers={"Range": f"bytes={len(data) + 5}-"}).status_code == 416
    assert client.get(url[:-3] + "abc").status_code == 403                       # tampered signature
    asset_id = url.split("/media/")[1].split("?")[0]
    expired = signed_query(app.state.settings.secret_key, "media", asset_id, -10)
    assert client.get(f"/api/v1/media/{asset_id}?{expired}").status_code == 403
    upload_sig = signed_query(app.state.settings.secret_key, "upload", asset_id, 60)   # a signature for another purpose does not work
    assert client.get(f"/api/v1/media/{asset_id}?{upload_sig}").status_code == 403


def test_upload_link_cannot_be_reused_or_forged(coach, video, client):
    match = coach.new_match()
    target = coach.post(f"/matches/{match['id']}/upload", {"filename": "clip.mp4", "size_bytes": video.stat().st_size}).json()
    url = target["upload"]["url"].replace("http://testserver", "")
    assert client.put(url.replace("sig=", "sig=x"), content=b"data").status_code == 403
    assert client.put(url, content=b"").status_code == 422
    assert coach.post(f"/assets/{target['asset']['id']}/complete").status_code == 409     # nothing uploaded yet
    assert client.put(url, content=video.read_bytes()).status_code == 204
    assert coach.post(f"/assets/{target['asset']['id']}/complete").status_code == 200
    assert client.put(url, content=b"overwrite").status_code == 409                       # the original cannot be replaced


def test_non_video_is_rejected_before_processing(coach, client, video, tmp_path):
    bad = tmp_path / "notes.mp4"
    bad.write_bytes(b"this is not a video" * 100)
    match = coach.new_match()
    target = coach.post(f"/matches/{match['id']}/upload", {"filename": bad.name, "size_bytes": bad.stat().st_size}).json()
    url = target["upload"]["url"].replace("http://testserver", "")
    assert client.put(url, content=bad.read_bytes()).status_code == 204
    r = coach.post(f"/assets/{target['asset']['id']}/complete")
    assert r.status_code == 422 and "not a video" in r.json()["detail"]
    assert coach.get(f"/matches/{match['id']}/status").json()["run"] is None          # nothing queued
    # the rejected file was removed and the same link takes the real recording
    assert client.put(url, content=video.read_bytes()).status_code == 204
    assert coach.post(f"/assets/{target['asset']['id']}/complete").status_code == 200


def test_container_signatures():
    from pbapi.pipeline.video import container_of

    assert container_of(b"\x00\x00\x00\x18ftypisom") == "mp4"
    assert container_of(b"\x00\x00\x00\x08wide\x00\x00") == "mp4"          # QuickTime MOV
    assert container_of(bytes.fromhex("1a45dfa3") + bytes(8)) == "matroska"
    assert container_of(b"RIFF\x00\x00\x00\x00AVI ") == "avi"
    assert container_of(b"%PDF-1.7\n") is None and container_of(b"") is None


def test_unreadable_file_fails_without_retry(coach, worker, tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"this is not a video" * 100)   # right header, broken body
    match = coach.new_match()
    coach.upload(match["id"], bad)
    assert worker.run_once() is True
    status = coach.get(f"/matches/{match['id']}/status").json()
    assert status["status"] == "failed" and "could not be opened" in status["status_detail"]
    assert status["run"]["attempts"] == 1 and worker.run_once() is False


def test_stage_error_retries_then_fails_then_manual_retry_works(coach, worker, video, perception, app):
    match = coach.new_match()
    coach.upload(match["id"], video)
    perception.error = RuntimeError("GPU fell over")
    for attempt in (1, 2, 3):
        with app.state.session_factory() as db:   # skip the retry back-off
            db.execute(update(Job).values(available_at=utcnow() - timedelta(seconds=1)))
            db.commit()
        assert worker.run_once() is True
        status = coach.get(f"/matches/{match['id']}/status").json()
        if attempt < 3:
            assert status["status"] == "queued" and status["run"]["retrying"] is True and "GPU fell over" in status["status_detail"]
    assert status["status"] == "failed" and "GPU fell over" in status["run"]["error"]
    assert perception.calls == 3

    perception.error = None
    perception.result = perception_result()
    r = coach.post(f"/matches/{match['id']}/runs")
    assert r.status_code == 201
    assert coach.post(f"/matches/{match['id']}/runs").status_code == 409        # already queued
    assert worker.run_once() is True
    assert coach.get(f"/matches/{match['id']}/status").json()["status"] == "partial"
    assert len(coach.get(f"/matches/{match['id']}/tracks").json()) == 4


def test_reprocessing_never_duplicates_and_keeps_human_work(coach, worker, video, perception, app):
    match = coach.new_match()
    mid = match["id"]
    perception.result = perception_result(
        rallies=[{"start_ms": 500, "end_ms": 2500, "confidence": 0.9, "model_version": "fake-rally-1"},
                 {"start_ms": 3000, "end_ms": 5500, "confidence": 0.5, "model_version": "fake-rally-1", "tags": ["check: maybe two points"]}],
        events=[{"timestamp_ms": 600, "shot_class": "serve", "actor_track_id": "1", "confidence": 0.95, "model_version": "fake-shot-1"},
                {"timestamp_ms": 1800, "shot_class": "return", "actor_track_id": "3", "confidence": 0.6, "model_version": "fake-shot-1"},
                {"timestamp_ms": 3300, "shot_class": "unknown", "actor_track_id": None, "confidence": 0.3, "model_version": "fake-shot-1"}])
    coach.upload(mid, video)
    worker.run_once()
    data = coach.get(f"/matches/{mid}/rallies").json()
    assert [len(r["events"]) for r in data["rallies"]] == [2, 1]
    assert [r["tags"] for r in data["rallies"]] == [[], ["check: maybe two points"]]   # detector notes reach the dashboard
    assert data["rallies"][1]["needs_review"] and data["rallies"][0]["events"][1]["annotation_status"] == "needs_review"
    assert data["rallies"][0]["events"][0]["provenance"] == "model_candidate" and data["rallies"][0]["events"][0]["model_version"] == "fake-shot-1"

    # the coach assigns a player to track 1 and corrects one shot
    tracks = coach.get(f"/matches/{mid}/tracks").json()
    player = match["players"]["us"][0]["id"]
    track1 = next(t for t in tracks if t["label"] == "1")
    assert coach.patch(f"/tracks/{track1['id']}", {"match_player_id": player}).status_code == 200
    shot = data["rallies"][0]["events"][1]
    assert coach.patch(f"/events/{shot['id']}", {"shot_class": "drive"}).status_code == 200
    # verifying a rally by mistake can be undone: it goes back to being the model's candidate (a re-run may replace it)
    second = data["rallies"][1]["id"]
    assert coach.patch(f"/rallies/{second}", {"verified": True}).json()["rallies"][1]["provenance"] == "coach_verified"
    undone = coach.patch(f"/rallies/{second}", {"verified": False}).json()["rallies"][1]
    assert undone["provenance"] == "model_candidate" and undone["needs_review"]

    # run again: the model now says something different about the corrected shot
    perception.result["events"][1]["shot_class"] = "lob"
    coach.post(f"/matches/{mid}/runs")
    worker.run_once()
    with app.state.session_factory() as db:
        assert db.execute(select(Track).where(Track.match_id == mid)).scalars().all().__len__() == 4
        assert len(db.execute(select(Rally).where(Rally.match_id == mid)).scalars().all()) == 2
        events = db.execute(select(Event).where(Event.match_id == mid).order_by(Event.timestamp_ms)).scalars().all()
        assert [e.shot_class for e in events] == ["serve", "drive", "unknown"]           # corrected shot kept, not duplicated
        assert events[1].provenance == "coach_corrected" and events[1].original["shot_class"] == "return"
    tracks = coach.get(f"/matches/{mid}/tracks").json()
    assert next(t for t in tracks if t["label"] == "1")["match_player_id"] == player     # identity carried over to the new tracks
    again = coach.get(f"/matches/{mid}/rallies").json()["rallies"]
    assert [len(r["events"]) for r in again] == [2, 1]          # the corrected shot sits in the new rally, not outside any
    hitter = again[0]["events"][0]["hitter_id"]
    assert hitter == player
    assert len(coach.get(f"/matches/{mid}/runs").json()) == 2


def test_manual_calibration_is_passed_to_perception(coach, worker, video, perception, calibration_body):
    match = coach.new_match()
    assert coach.put(f"/matches/{match['id']}/calibration", calibration_body).status_code == 200
    coach.upload(match["id"], video)
    worker.run_once()
    assert perception.homographies[-1] is not None and len(perception.homographies[-1]) == 3


def test_job_queue_claim_and_stale_recovery(coach, video, app):
    match = coach.new_match()
    coach.upload(match["id"], video)
    factory = app.state.session_factory
    with factory() as a, factory() as b:
        first = jobs.claim(a, "w1")
        assert first is not None and first.attempts == 1
        assert jobs.claim(b, "w2") is None                                   # a job is taken exactly once
        a.execute(update(Job).values(heartbeat_at=utcnow() - timedelta(hours=1)))
        a.commit()
        assert jobs.recover_stale(b, stale_seconds=60) == 1
        again = jobs.claim(b, "w2")
        assert again is not None and again.attempts == 2 and again.locked_by == "w2"
        # re-queueing the same run reuses the same job row
        run = b.get(ProcessingRun, again.run_id)
        jobs.finish(b, again)
        jobs.enqueue_run(b, run, 3)
        b.commit()
        assert len(b.execute(select(Job)).scalars().all()) == 1 and b.get(Job, again.id).status == "queued"


def test_worker_marks_abandoned_run_failed(coach, video, app, worker):
    match = coach.new_match()
    coach.upload(match["id"], video)
    with app.state.session_factory() as db:
        job = jobs.claim(db, "dead-worker")
        db.execute(update(Job).values(attempts=3, heartbeat_at=utcnow() - timedelta(hours=1)))
        db.execute(update(ProcessingRun).values(status="processing"))
        db.execute(update(Match).values(status="processing"))
        db.commit()
        assert job is not None
    assert worker.run_once() is False
    status = coach.get(f"/matches/{match['id']}/status").json()
    assert status["status"] == "failed" and "stopped responding" in status["status_detail"]


def test_footage_quality_warnings(coach, worker, tmp_path):
    match = coach.new_match()
    coach.upload(match["id"], write_video(tmp_path / "dark.mp4", black=True))
    worker.run_once()
    stages = coach.get(f"/matches/{match['id']}/status").json()["run"]["stages"]
    assert any("black" in w for w in stages["quality"]["warnings"])
    assert any("720p" in w for w in stages["ingest"]["warnings"])


def test_delete_removes_video_and_derived_data(coach, worker, video, perception, app):
    perception.result = perception_result(rallies=[{"start_ms": 500, "end_ms": 2500, "confidence": 0.9}])
    match = coach.new_match()
    mid = match["id"]
    coach.upload(mid, video)
    worker.run_once()
    storage = app.state.storage
    with app.state.session_factory() as db:
        key = db.execute(select(Asset.storage_key).where(Asset.match_id == mid)).scalar_one()
    assert storage.exists(key)
    assert coach.delete(f"/matches/{mid}", {"confirm": "yes"}).status_code == 422
    r = coach.delete(f"/matches/{mid}", {"confirm": "delete", "reason": "player asked"})
    assert r.status_code == 200 and r.json()["exceptions"] == [] and r.json()["removed"]["files"] >= 1
    assert not storage.exists(key)
    assert coach.get(f"/matches/{mid}").status_code == 404 and coach.get(f"/workspaces/{coach.ws}/matches").json() == []
    with app.state.session_factory() as db:
        for model in (Asset, Track, Rally, Event, ProcessingRun):
            assert db.execute(select(model).where(model.match_id == mid)).first() is None, model.__name__
        log = db.execute(select(AuditLog).where(AuditLog.match_id == mid, AuditLog.action == "match.deleted")).scalar_one()
        assert log.detail["completed"] is True and log.detail["reason"] == "player asked" and log.actor_id == coach.user["id"]


def test_retention_purge(coach, worker, video, app):
    from pbapi.deletion import purge_expired

    old, new = coach.new_match(event="Old"), coach.new_match(event="New")
    coach.upload(old["id"], video)
    worker.run_once()
    with app.state.session_factory() as db:
        assert purge_expired(db, app.state.storage) == []                    # no retention period set: nothing is purged
        db.execute(update(Match).where(Match.id == old["id"]).values(created_at=utcnow() - timedelta(days=40)))
        db.commit()
    assert coach.patch(f"/workspaces/{coach.ws}", {"retention_days": 30}).status_code == 200
    with app.state.session_factory() as db:
        assert [r["match_id"] for r in purge_expired(db, app.state.storage, dry_run=True)] == [old["id"]]
        assert [r["match_id"] for r in purge_expired(db, app.state.storage)] == [old["id"]]
    assert [m["id"] for m in coach.get(f"/workspaces/{coach.ws}/matches").json()] == [new["id"]]


def test_audit_trail_records_actor_and_time(coach, video, worker):
    match = coach.new_match()
    coach.upload(match["id"], video)
    worker.run_once()
    rows = coach.get(f"/workspaces/{coach.ws}/audit").json()
    actions = [r["action"] for r in rows]
    for expected in ("workspace.created", "match.created", "video.uploaded", "run.finished"):
        assert expected in actions
    upload = next(r for r in rows if r["action"] == "video.uploaded")
    assert upload["actor"] == "Coach" and upload["created_at"].endswith("Z") and upload["match_id"] == match["id"]
    assert next(r for r in rows if r["action"] == "run.finished")["actor"] == "system"


def test_status_polling_is_cheap(coach, sim_match):
    start = time.perf_counter()
    for _ in range(20):
        assert coach.get(f"/matches/{sim_match}/status").status_code == 200
    assert time.perf_counter() - start < 3.0


def test_other_users_cannot_complete_or_fetch_upload(coach, client, video):
    other = Session(client, "other@example.test")
    match = coach.new_match()
    target = coach.post(f"/matches/{match['id']}/upload", {"filename": "clip.mp4", "size_bytes": video.stat().st_size}).json()
    assert other.post(f"/assets/{target['asset']['id']}/complete").status_code == 404
    assert other.get(f"/matches/{match['id']}/video").status_code == 404


def test_serve_and_return_are_typed_from_the_order_of_shots(coach, worker, video, perception, app):
    mid = coach.new_match()["id"]

    def shot(t: int) -> dict:
        return {"timestamp_ms": t, "shot_class": "unknown", "actor_track_id": None, "confidence": 0.4, "model_version": "fake-sound-1"}

    perception.result = perception_result(
        rallies=[{"start_ms": 500, "end_ms": 6000, "confidence": 0.4, "model_version": "fake-rally-1"},    # return 1.2 s after the serve
                 {"start_ms": 7000, "end_ms": 11500, "confidence": 0.4, "model_version": "fake-rally-1"},  # return too quiet: next sound 3.4 s on
                 {"start_ms": 12000, "end_ms": 15000, "confidence": 0.4, "model_version": "fake-rally-1"}, # 0.4 s apart: one is a bounce
                 {"start_ms": 16000, "end_ms": 19000, "confidence": 0.4, "model_version": "fake-rally-1",
                  "tags": ["cut off: started before the video"]}],
        events=[shot(t) for t in (1000, 2200, 3000, 7500, 10900, 12500, 12900, 14000, 16500, 17800)])
    coach.upload(mid, video)
    worker.run_once()

    def classes() -> dict[int, str]:
        with app.state.session_factory() as db:
            return {e.timestamp_ms: e.shot_class for e in db.execute(select(Event).where(Event.match_id == mid, Event.deleted.is_(False))).scalars()}

    assert classes() == {1000: "serve", 2200: "return", 3000: "unknown", 7500: "serve", 10900: "unknown",
                         12500: "unknown", 12900: "unknown", 14000: "unknown", 16500: "unknown", 17800: "unknown"}
    first = coach.get(f"/matches/{mid}/rallies").json()["rallies"][0]
    assert first["events"][0]["annotation_status"] == "needs_review" and first["events"][0]["hitter_id"] is None

    # the first sound turns out to be a tap before the point: moving the start re-types the shots, the old guess goes back to unknown
    assert coach.patch(f"/rallies/{first['id']}", {"start_ms": 1500}).status_code == 200
    after = classes()
    assert (after[1000], after[2200], after[3000]) == ("unknown", "serve", "return")
