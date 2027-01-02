"""Packaging checked rallies into a dataset version the training commands can read."""

import json

import numpy as np
import pytest

from pbapi import training_data as td
from pbapi.models import Asset, Calibration, Event, Match, MatchPlayer, Track


def _checked_match(coach, app, filename: str, starts=(1000, 11_000), clip: tuple[int, int] | None = None) -> str:
    """A match with named tracks, court marks and one verified shot per player in each rally."""
    from pbapi.simulate import IMAGE_H, IMAGE_W, landmarks_px
    from pbapi import calibration as calib

    match = coach.new_match()
    zero = clip[0] if clip else 0
    fitted = calib.fit({k: list(v) for k, v in landmarks_px().items()}, IMAGE_W, IMAGE_H)
    with app.state.session_factory() as db:
        m = db.get(Match, match["id"])
        m.rights_status = "authorised"
        if clip:
            m.clip_start_ms, m.clip_end_ms = clip
        db.add(Asset(workspace_id=m.workspace_id, match_id=m.id, kind="source_video", storage_key="x", filename=filename, sha256=match["id"] * 2,
                     duration_ms=zero + 20_000, fps=60.0, width=IMAGE_W, height=IMAGE_H, status="validated"))
        db.add(Calibration(match_id=m.id, source="manual", landmarks={}, homography=fitted["homography"], image_width=IMAGE_W, image_height=IMAGE_H,
                           frame_ms=0, n_points=12, mean_px=0, max_px=0, mean_m=0, quality="good", is_active=True))
        players = db.query(MatchPlayer).filter(MatchPlayer.match_id == m.id).order_by(MatchPlayer.team, MatchPlayer.position).all()
        for k, p in enumerate(players):
            points = [[zero + t, 300 + 200 * k, 300, 360 + 200 * k, 500, 0.9] for t in range(0, 20_000, 100) if not 5000 < t < 7000]
            db.add(Track(match_id=m.id, label=f"{k}.2", match_player_id=p.id, start_ms=zero, end_ms=zero + 19_900, n_points=len(points),
                         mean_confidence=0.9, coverage=1.0, model_version="t", points=points, assigned_by="person"))
        ids = [p.id for p in players]
        db.commit()
    for s in starts:
        coach.post(f"/matches/{match['id']}/rallies", {"start_ms": zero + s, "end_ms": zero + s + 5000})
        for i, pid in enumerate(ids):
            r = coach.post(f"/matches/{match['id']}/events", {"timestamp_ms": zero + s + 200 + 900 * i, "shot_class": ["serve", "return", "drop", "dink"][i],
                                                              "actor_player_id": pid})
            assert r.status_code == 201, r.text
    return match["id"]



def _package(app, name, tmp_path):
    with app.state.session_factory() as db:
        return td.package(db, name, tmp_path / "ml")


def test_a_package_is_readable_and_every_hitter_is_found(coach, app, tmp_path):
    pytest.importorskip("torch", reason="needs the ML runtime: pip install -e ml[train]")
    from pbml.components.shot_classification import MODEL_DEFAULTS, build_shots
    from pbml.datasets import SequenceItem, load_split
    from pbml.features import MatchFeatures

    a = _checked_match(coach, app, "GOPR0266.MP4")
    with pytest.raises(td.PackageError, match="no checked rallies"):
        _package(app, "ds-v1", tmp_path)                                    # nobody opted in yet
    coach.patch(f"/workspaces/{coach.ws}", {"training_opt_in": True})
    b = _checked_match(coach, app, "GP010272.MP4", clip=(60_000, 80_000))
    made = _package(app, "ds-v1", tmp_path)
    assert {m["recording"] for m in made["matches"]} == {"rec-0266", "rec-0272"} and set(made["recordings"].values()) == {"train", "val"}

    root = tmp_path / "ml" / "data" / "ds-v1"
    items = [i for s in ("train", "val") for i in load_split(root, tmp_path / "ml/datasets/splits/ds-v1.json", SequenceItem, s, "train")]
    assert {i.item_id for i in items} == {a, b}
    shots, skipped = build_shots(root, items, MODEL_DEFAULTS, ["serve", "return", "drop", "dink", "unknown"])
    assert len(shots) == 16 and skipped == {"no_class": 0, "no_hitter": 0}
    part = next(i for i in items if i.item_id == b)
    assert part.rallies[0].start_ms == 1000 and part.events[0].timestamp_ms == 1200      # counted from the start of the part
    mf = MatchFeatures.load(root / part.features)
    seen = np.isfinite(mf.players_box[:, 0, 0])
    assert mf.fps == 30 and seen[30:140].all()                                            # 10 boxes a second, every frame filled
    assert not seen[160:200].any()                                                        # a real gap stays a gap


def test_versions_are_kept_and_recordings_never_change_sides(coach, app, tmp_path):
    coach.patch(f"/workspaces/{coach.ws}", {"training_opt_in": True})
    _checked_match(coach, app, "GOPR0266.MP4")
    first = _package(app, "ds-v1", tmp_path)
    assert first["recordings"] == {"rec-0266": "train"}
    with pytest.raises(td.PackageError, match="exists already"):
        _package(app, "ds-v1", tmp_path)
    with pytest.raises(td.PackageError, match="name"):
        _package(app, "../ds", tmp_path)
    _checked_match(coach, app, "GP010266.MP4")                               # the next chapter of the same recording
    _checked_match(coach, app, "GOPR0272.MP4", starts=(1000, 7000, 13_000))
    assert _package(app, "ds-v2", tmp_path)["recordings"] == {"rec-0266": "train", "rec-0272": "val"}


def test_choose_splits():
    assert td.choose_splits({"a": 3, "b": 9, "c": 5, "d": 1}, {}) == {"b": "train", "c": "val", "a": "test", "d": "train"}
    assert td.choose_splits({"a": 3, "b": 9}, {"a": "test"}) == {"a": "test", "b": "train"}


def test_a_rally_with_an_unchecked_shot_is_left_out(coach, app, tmp_path):
    coach.patch(f"/workspaces/{coach.ws}", {"training_opt_in": True})
    mid = _checked_match(coach, app, "a.mp4")
    with app.state.session_factory() as db:
        shot = db.query(Event).filter(Event.match_id == mid).order_by(Event.timestamp_ms.desc()).first()
        shot.provenance, shot.annotation_status = "model_candidate", "needs_review"
        db.commit()
    made = _package(app, "ds-v1", tmp_path)
    assert made["matches"][0]["rallies"] == 1 and "1 verified rallies left out" in made["skipped"][0][1]
    labels = json.loads((tmp_path / "ml/data/ds-v1/labels.jsonl").read_text())
    assert labels["labelled_spans"] == [{"start_ms": 0, "end_ms": 8000}]
