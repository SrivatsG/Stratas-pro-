"""Naming each player once: the other tracks follow from looks and position rules, and a person's names win."""

from __future__ import annotations

import numpy as np
from conftest import perception_result

from pbapi import identity, naming
from pbml import court

D = 12 * 4 + 6 + 1          # one region of the clothing description (pbml.components.player_identity)


def look(k: int, noise: float = 0.0, rng=None) -> list[float]:
    """A clothing description with player k's colours (distinct bins per player)."""
    v = np.full(2 * D, 0.002)
    v[3 * k] += 1.0
    v[D + 3 * k + 1] += 1.0
    if noise and rng is not None:
        v = v + rng.uniform(0, noise, v.shape)
    return [float(x) for x in v / v.sum()]


def appearance(k: int, n: int = 6, rng=None) -> dict:
    rng = rng or np.random.default_rng(k)
    samples = [look(k, 0.01, rng) for _ in range(n)]
    return {"version": "test", "vector": list(np.mean(samples, axis=0)), "samples": n, "per_sample": samples}


def track(tid: str, k: int, t0: int, t1: int, x: float, app: dict | None) -> dict:
    return {"id": tid, "label": tid, "appearance": app,
            "points": [[t, x, 100.0, x + 40, 220.0, 0.9] for t in range(t0, t1, 100)]}


PLAYERS = [{"id": "A", "team": "us"}, {"id": "B", "team": "us"}, {"id": "C", "team": "them"}, {"id": "D", "team": "them"}]


def fragmented() -> list[dict]:
    """Each player tracked in three pieces, one after another; a spectator; a track that switches people."""
    out = []
    for k, pid in enumerate("ABCD"):
        for j, (t0, t1) in enumerate(((0, 3000), (3200, 7000), (7300, 12000))):
            out.append(track(f"{pid}{j}", k, t0, t1, 10 + 300 * k, appearance(k)))
    out.append(track("watcher", 0, 0, 12000, 1500, {"version": "t", "vector": look(9), "samples": 6}))
    return out


def test_every_track_follows_from_one_name_per_player():
    infos = identity.prepare(fragmented(), None)
    seeds = {"A1": "A", "B1": "B", "C1": "C", "D1": "D"}
    dec = identity.assign(infos, PLAYERS, seeds)
    for tid, d in dec.items():
        if tid == "watcher":
            assert d.player_id is None and "look like" in d.reason
        else:
            assert d.player_id == tid[0], (tid, d)
            assert d.confidence >= identity.CHECK_BELOW
    assert not identity.clashes(infos, {**seeds, **{t: d.player_id for t, d in dec.items() if d.player_id}})


def test_a_player_is_never_in_two_places_at_once():
    # two tracks that look exactly like A, on screen together in different places: only one can be A
    tracks = [track("A0", 0, 0, 5000, 10, appearance(0)), track("twin", 0, 0, 5000, 600, appearance(0, rng=np.random.default_rng(7))),
              *(track(f"{p}0", k, 0, 5000, 300 * k + 900, appearance(k)) for k, p in enumerate("BCD", start=1))]
    infos = identity.prepare(tracks, None)
    dec = identity.assign(infos, PLAYERS, {"A0": "A", "B0": "B", "C0": "C", "D0": "D"})
    assert dec["twin"].player_id != "A"


def test_a_handover_with_two_boxes_on_one_person_is_not_a_clash():
    a = track("a", 0, 0, 3000, 10, None)
    b = track("b", 0, 2500, 6000, 12, None)       # overlaps a for 0.5 s with nearly the same box
    infos = identity.prepare([a, b], None)
    assert identity.apart_ms(infos[0], infos[1])[0] == 0
    far = identity.prepare([a, track("c", 0, 0, 6000, 400, None)], None)
    assert identity.apart_ms(far[0], far[1])[0] > identity.OVERLAP_ALLOWED_MS


def test_a_track_that_switches_people_is_flagged():
    tracks = fragmented()
    rng = np.random.default_rng(3)
    mixed = [look(2, 0.01, rng) for _ in range(4)] + [look(3, 0.01, rng) for _ in range(3)]
    tracks.append({**track("mixed", 2, 12100, 15000, 610, None),
                   "appearance": {"version": "t", "vector": list(np.mean(mixed, axis=0)), "samples": 7, "per_sample": mixed}})
    infos = identity.prepare(tracks, None)
    dec = identity.assign(infos, PLAYERS, {"A1": "A", "B1": "B", "C1": "C", "D1": "D"})
    # never trusted: either flagged for a check or left unnamed
    d = dec["mixed"]
    assert d.player_id is None or (d.confidence < identity.CHECK_BELOW and "two people" in d.reason), d
    # and the detector itself: 3 of 7 samples look like D, not C
    protos = {pid: np.asarray(look(k)) for k, pid in enumerate("ABCD")}
    m = next(i for i in infos if i.id == "mixed")
    assert identity._other_look_share(m, "C", protos) >= identity.MIXED_SHARE


def test_spectator_sitting_beside_the_court_is_left_out():
    h = court.fit_homography(court.COURT_POINTS[:4], np.array([[300, 1000], [1600, 1000], [750, 400], [1150, 400]], float))[0]
    u, v = court.project(h, np.array([[-court.COURT_WIDTH_M / 2 - 1.0, 6.0]]))[0]
    sitting = {"id": "s", "label": "s", "appearance": appearance(0), "points": [[t, u - 20, v - 90, u + 20, v, 0.9] for t in range(0, 8000, 100)]}
    infos = identity.prepare([sitting], h.tolist())
    assert identity.is_spectator(infos[0])


def test_serve_and_return_from_positions():
    team = {"A": "us", "B": "us", "C": "them", "D": "them"}
    net = court.NET_Y_M
    # "us" serve from the near end, right side (x > 0); "them" receive: returner deep on the diagonal (x < 0), partner at the kitchen
    at_serve = {"A": np.array([1.5, -0.3]), "B": np.array([-1.5, 0.2]), "C": np.array([-1.4, 13.6]), "D": np.array([1.5, net + 2.0])}
    at_ret = {"A": np.array([1.4, 0.5]), "B": np.array([-1.3, 0.6]), "C": np.array([-1.3, 13.5]), "D": np.array([1.4, net + 2.1])}
    assert naming.serve_and_return(team, at_serve, at_ret) == ("A", "C")
    # everyone at the kitchen: not a serve
    close = {k: np.array([v[0], net + (2.0 if v[1] > net else -2.0)]) for k, v in at_ret.items()}
    assert naming.serve_and_return(team, close, close) is None


# ---------- through the API ----------

def _processed(coach, perception, worker, video, tracks: list[dict]) -> str:
    m = coach.new_match()
    result = perception_result(0)
    result["tracks"] = [{"track_id": t["label"], "model_version": "fake-detector-1", "points": t["points"], "appearance": t["appearance"]}
                        for t in tracks]
    perception.result = result
    coach.upload(m["id"], video)
    assert worker.run_once()
    return m["id"]


def test_name_each_player_once_then_name_the_rest(coach, perception, worker, video):
    mid = _processed(coach, perception, worker, video, [t for t in fragmented() if t["id"] != "watcher"])
    match = coach.get(f"/matches/{mid}").json()
    people = match["players"]["us"] + match["players"]["them"]
    tracks = {t["label"]: t for t in coach.get(f"/matches/{mid}/tracks").json()}
    assert all(t["assigned_by"] is None for t in tracks.values())

    r = coach.post(f"/matches/{mid}/tracks/name-all")
    assert r.status_code == 422 and "Still missing" in r.json()["detail"]

    for k, pid in enumerate("ABCD"):
        assert coach.patch(f"/tracks/{tracks[pid + '1']['id']}", {"match_player_id": people[k]["id"]}).status_code == 200
    # a person may not put one player in two places at once
    clash = coach.patch(f"/tracks/{tracks['B1']['id']}", {"match_player_id": people[0]["id"]})
    assert clash.status_code == 409 and "already on #A1" in clash.json()["detail"]

    r = coach.post(f"/matches/{mid}/tracks/name-all")
    assert r.status_code == 200, r.text
    assert r.json()["summary"]["named"] == 8 and r.json()["summary"]["to_check"] == 0
    after = {t["label"]: t for t in r.json()["tracks"]}
    for label, t in after.items():
        assert t["match_player_id"] == people["ABCD".index(label[0])]["id"], label
        assert t["assigned_by"] == ("person" if label.endswith("1") else "auto")

    # a person's correction wins, and clashing automatic names give way
    fix = coach.patch(f"/tracks/{after['A2']['id']}", {"match_player_id": people[1]["id"]})
    assert fix.status_code == 200 and fix.json()["assigned_by"] == "person"
    again = {t["label"]: t for t in coach.get(f"/matches/{mid}/tracks").json()}
    assert again["B2"]["match_player_id"] != people[1]["id"]          # B can no longer be in both places
    assert again["A1"]["assigned_by"] == "person"

    named = sum(1 for t in again.values() if t["match_player_id"])
    cleared = coach.post(f"/matches/{mid}/tracks/clear-names")
    assert cleared.status_code == 200 and cleared.json()["cleared"] == named
    assert all(t["match_player_id"] is None for t in coach.get(f"/matches/{mid}/tracks").json())


def test_clashing_names_from_a_person_stop_automatic_naming(coach, perception, worker, video, app):
    mid = _processed(coach, perception, worker, video, [t for t in fragmented() if t["id"] != "watcher"])
    people = (lambda m: m["players"]["us"] + m["players"]["them"])(coach.get(f"/matches/{mid}").json())
    tracks = {t["label"]: t for t in coach.get(f"/matches/{mid}/tracks").json()}
    from pbapi.models import Track
    with app.state.session_factory() as db:     # names set before clashes were refused (as on matches named by hand earlier)
        for label, k in (("A1", 0), ("B1", 0), ("C1", 2), ("D1", 3)):
            t = db.get(Track, tracks[label]["id"])
            t.match_player_id, t.assigned_by = people[k]["id"], "person"
        db.commit()
    r = coach.post(f"/matches/{mid}/tracks/name-all")
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "Ben Roy" in detail or "Still missing" in detail
