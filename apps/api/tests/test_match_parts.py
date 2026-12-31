"""One match filmed in parts: grouping, a match that is only part of a video, and videos read in place."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from conftest import Session, perception_result, write_video
from pbapi.config import load_settings
from pbapi.models import Match, MatchPlayer
from pbapi.pipeline import video as video_checks
from pbapi.storage import LocalStorage, library_key

RALLIES = [{"start_ms": 2100 + 40 * i, "end_ms": 2130 + 40 * i, "confidence": 0.9, "model_version": "r"} for i in range(6)]


def processed(coach, worker, perception, video, *, clip=None, app=None, rallies=RALLIES, **over) -> str:
    match = coach.new_match(**over)
    if clip:
        with app.state.session_factory() as db:
            row = db.get(Match, match["id"])
            row.clip_start_ms, row.clip_end_ms = clip
            db.commit()
    perception.result = perception_result(rallies=rallies, events=[])
    coach.upload(match["id"], video)
    assert worker.run_once()
    return match["id"]


def win_all(coach, match_id: str, team: str) -> None:
    for r in coach.get(f"/matches/{match_id}/rallies").json()["rallies"]:
        assert coach.patch(f"/rallies/{r['id']}", {"winner": team}).status_code == 200


def test_library_videos_are_read_in_place_and_never_changed(tmp_path):
    library = tmp_path / "videos"
    library.mkdir()
    original = library / "match.mp4"
    original.write_bytes(b"original")
    (tmp_path / "private.txt").write_text("x")
    base = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_STORAGE_DIR": str(tmp_path / "storage"),
                          "PB_LIBRARY_DIR": str(library)})
    storage = LocalStorage(base)
    key = library_key("match.mp4")
    assert storage.read_bytes(key) == b"original" and storage.size(key) == 8
    with storage.local_copy(key, tmp_path / "work") as path:
        assert path == original.resolve()
    for change in (lambda: storage.delete_key(key), lambda: storage.put_bytes(key, b"new"), lambda: storage.delete_prefix("library/"),
                   lambda: storage.put_file(key, original), lambda: storage.write_stream(key, iter([b"new"]), 99)):
        with pytest.raises(ValueError):
            change()
    with pytest.raises(ValueError):
        storage.path("library/../private.txt")
    with pytest.raises(ValueError):
        LocalStorage(base.with_(library_dir=None)).path(key)
    assert original.read_bytes() == b"original"


def test_only_the_chosen_part_of_a_video_is_processed(app, coach, worker, perception, video):
    match_id = processed(coach, worker, perception, video, clip=(2000, 5000), app=app)
    assert perception.windows == [(2000, 5000)]
    match = coach.get(f"/matches/{match_id}").json()
    assert match["clip"] == {"start_ms": 2000, "end_ms": 5000} and match["status"] in ("completed", "partial")
    run = coach.get(f"/matches/{match_id}/runs").json()[0]
    assert run["manifest"]["input"]["clip_ms"] == [2000, 5000]
    assert run["manifest"]["stages"]["quality"]["detail"] == "3 frames sampled"       # one a second, inside the part


def test_a_whole_video_is_processed_as_before(coach, worker, perception, video):
    match_id = processed(coach, worker, perception, video)
    assert perception.windows == [None] and coach.get(f"/matches/{match_id}").json()["clip"] is None


def test_a_part_after_the_end_of_the_video_fails_with_a_reason(app, coach, worker, perception, video):
    match_id = processed(coach, worker, perception, video, clip=(60_000, None), app=app)
    match = coach.get(f"/matches/{match_id}").json()
    assert match["status"] == "failed" and "after the end of its video" in match["status_detail"]


def test_quality_check_ignores_what_is_outside_the_part(tmp_path):
    import cv2

    dark, light = write_video(tmp_path / "d.mp4", black=True), write_video(tmp_path / "l.mp4")
    out = cv2.VideoWriter(str(tmp_path / "both.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for path in (dark, light):
        cap = cv2.VideoCapture(str(path))
        while (got := cap.read())[0]:
            out.write(got[1])
        cap.release()
    out.release()
    assert video_checks.assess_quality(tmp_path / "both.mp4")["flags"]["black_frames"]
    assert not video_checks.assess_quality(tmp_path / "both.mp4", window=(6500, None))["flags"]["black_frames"]


def test_parts_are_one_match_and_each_player_adds_up_their_own_parts(coach, worker, perception, video):
    a = processed(coach, worker, perception, video, event="Part A")
    b = processed(coach, worker, perception, video, event="Part B", team_them=[{"name": "Eve Hall"}, {"name": "Di Fox"}])
    win_all(coach, a, "us")
    win_all(coach, b, "them")
    r = coach.post(f"/workspaces/{coach.ws}/groups", {"name": "Long match", "match_ids": [b, a]})
    assert r.status_code == 201, r.text
    group = r.json()
    assert [p["id"] for p in group["parts"]] == [b, a] and [p["group"]["position"] for p in group["parts"]] == [1, 2]
    assert group["totals"]["parts"] == 2 and group["totals"]["rallies"] == 12 and group["totals"]["ready"] == 2
    people = {p["name"]: p for p in group["players"]}
    assert (people["Ana Lim"]["won"], people["Ana Lim"]["decided"], people["Ana Lim"]["parts"]) == (6, 12, [1, 2])
    assert (people["Cy Dale"]["won"], people["Cy Dale"]["decided"], people["Cy Dale"]["parts"]) == (0, 6, [2])       # plays in A only
    assert (people["Eve Hall"]["won"], people["Eve Hall"]["win_rate"]) == (6, 100.0)
    listed = coach.get(f"/workspaces/{coach.ws}/matches").json()
    assert {m["group"]["name"] for m in listed} == {"Long match"}

    # Neither part has 10 rallies, the match has 12: it counts, once.
    ana = next(p for p in coach.get(f"/workspaces/{coach.ws}/players").json() if p["name"] == "Ana Lim")
    assert ana["matches"] == 1
    profile = coach.get(f"/players/{ana['id']}/profile").json()
    assert profile["included_matches"] == 1 and profile["totals"]["rallies_decided"] == 12

    # Reorder, rename, take one out, take the group apart: the matches themselves stay.
    r = coach.patch(f"/groups/{group['id']}", {"name": "Renamed", "match_ids": [a]})
    assert [p["id"] for p in r.json()["parts"]] == [a] and r.json()["name"] == "Renamed"
    assert coach.get(f"/matches/{b}").json()["group"] is None
    assert coach.delete(f"/groups/{group['id']}").json() == {"removed": True, "parts": 1}
    assert coach.get(f"/matches/{a}").json()["group"] is None and coach.get(f"/groups/{group['id']}").status_code == 404


def test_naming_someone_once_names_them_in_every_part(app, coach, worker, perception, video):
    ids = [processed(coach, worker, perception, video, event=f"Part {i}") for i in range(2)]
    with app.state.session_factory() as db:          # as added from a folder: known by what they wear, not on the roster
        for slot in db.execute(select(MatchPlayer).where(MatchPlayer.match_id.in_(ids), MatchPlayer.name == "Cy Dale")).scalars():
            slot.name, slot.player_id = "Green shirt", None
        db.commit()
    group = coach.post(f"/workspaces/{coach.ws}/groups", {"name": "Long match", "match_ids": ids}).json()
    green = [p for p in group["players"] if p["name"] == "Green shirt"]
    assert len(green) == 1 and green[0]["player_id"] is None and green[0]["parts"] == [1, 2]
    assert group["parts"][0]["title"]["them"] == "Green shirt / Fox"
    assert coach.get(f"/workspaces/{coach.ws}/opponents").json() == []       # not scouted until named

    path = f"/groups/{group['id']}/name-player"
    assert coach.post(path, {"current": "Green shirt", "name": "Di Fox"}).status_code == 409        # already in that part
    assert coach.post(path, {"current": "Nobody", "name": "X"}).status_code == 404
    named = coach.post(path, {"current": "Green shirt", "name": "Gita Rao"}).json()
    assert {p["name"] for p in named["players"]} == {"Ana Lim", "Ben Roy", "Gita Rao", "Di Fox"}
    assert all(p["player_id"] for p in named["players"])
    for match_id in ids:
        assert "Gita Rao" in {p["name"] for p in coach.get(f"/matches/{match_id}/metrics").json()["values"]["players"]}
    met = coach.get(f"/workspaces/{coach.ws}/opponents").json()
    assert len(met) == 1 and met[0]["matches"] == 1       # two parts, one match


def test_groups_stay_inside_their_workspace(client, coach):
    mine = coach.new_match()["id"]
    other = Session(client, "other@example.test")
    theirs = other.new_match()["id"]
    assert coach.post(f"/workspaces/{coach.ws}/groups", {"name": "x", "match_ids": [mine, theirs]}).status_code == 422
    assert coach.post(f"/workspaces/{coach.ws}/groups", {"name": "x", "match_ids": [mine, mine]}).status_code == 422
    group = coach.post(f"/workspaces/{coach.ws}/groups", {"name": "x", "match_ids": [mine]}).json()
    assert coach.post(f"/workspaces/{coach.ws}/groups", {"name": "y", "match_ids": [mine]}).status_code == 409
    for call in (other.get(f"/groups/{group['id']}"), other.patch(f"/groups/{group['id']}", {"name": "z"}), other.delete(f"/groups/{group['id']}")):
        assert call.status_code == 404


def test_deleting_a_match_leaves_a_library_video_where_it_is(app, coach, tmp_path):
    from pbapi.models import Asset

    library = tmp_path / "videos"
    library.mkdir()
    original = write_video(library / "night.mp4")
    app.state.storage.settings = app.state.settings.with_(library_dir=library)
    match_id = coach.new_match()["id"]
    with app.state.session_factory() as db:
        ws = db.get(Match, match_id).workspace_id
        db.add(Asset(workspace_id=ws, match_id=match_id, filename=original.name, storage_key=library_key(original.name), status="uploaded",
                     size_bytes=original.stat().st_size, content_type="video/mp4"))
        db.commit()
    assert coach.get(f"/matches/{match_id}").json()["asset"]["in_place"] is True
    link = coach.get(f"/matches/{match_id}/video").json()["url"].replace("http://testserver", "")
    assert coach.client.get(link).content == original.read_bytes()
    assert coach.delete(f"/matches/{match_id}", {"confirm": "delete"}).json()["deleted"] and original.is_file()
