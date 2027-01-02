"""Singles: servers, hitters and winners from the rules, and singles kept apart from doubles."""

from __future__ import annotations

from pbapi.singles import RallyRow as R, follow_the_serve, take_turns

from conftest import perception_result, write_video

ONE_EACH = {"format": "singles", "team_us": [{"name": "Ana Lim"}], "team_them": [{"name": "Cy Dale"}]}


# ---------- the rules ----------

def test_the_winner_serves_next():
    rows = [R(server="us", winner="us"), R(follows=True, winner="them"), R(follows=True), R(follows=True)]
    assert follow_the_serve(rows) == [("us", "us", False), ("us", "them", False), ("them", None, False), (None, None, False)]


def test_the_next_server_won():
    assert follow_the_serve([R(server="us"), R(follows=True, server="them")])[0] == ("us", "them", False)


def test_nothing_crosses_a_break_and_contradictions_are_flagged():
    assert follow_the_serve([R(winner="us"), R(follows=False)])[1] == (None, None, False)
    assert follow_the_serve([R(winner="us"), R(follows=True, server="them")])[1] == ("them", None, True)


def test_players_hit_in_turn_until_a_gap_does_not_fit():
    times = [0, 1000, 2100, 3000]
    assert take_turns("us", times, [None] * 4) == ["us", "them", "us", "them"]
    assert take_turns("us", [0, 1000, 5000, 6000], [None] * 4) == ["us", "them", None, None]       # a shot was missed in between
    assert take_turns("us", [0, 1000, 1200, 2200], [None] * 4) == ["us", "them", None, None]       # one sound too many
    assert take_turns("us", [0, 1000, 5000, 6000], [None, None, "us", None]) == ["us", "them", "us", "them"]
    assert take_turns(None, times, [None] * 4) == [None] * 4


# ---------- through the API ----------

def singles_match(coach, perception, worker, tmp_path, **over) -> dict:
    """Three rallies of four shots each, one second apart, found by the machine."""
    m = coach.new_match(**ONE_EACH, **over)
    rallies = [{"start_ms": s, "end_ms": s + 4000, "confidence": 0.6, "model_version": "a"} for s in (0, 5000, 10_000)]
    events = [{"timestamp_ms": r["start_ms"] + 50 + 1000 * i, "shot_class": "unknown", "actor_track_id": None, "confidence": 0.5, "image_xy": None,
               "model_version": "a"} for r in rallies for i in range(4)]
    perception.result = perception_result(2, rallies, events)
    coach.upload(m["id"], write_video(tmp_path / "singles.mp4", seconds=15))
    assert worker.run_once()
    return coach.get(f"/matches/{m['id']}").json()


def rallies_of(coach, mid: str) -> list[dict]:
    return coach.get(f"/matches/{mid}/rallies").json()["rallies"]


def test_marking_winners_fills_in_servers_and_hitters(coach, perception, worker, tmp_path):
    m = singles_match(coach, perception, worker, tmp_path)
    assert perception.max_players == [2] and perception.singles == [True]
    us, them = m["players"]["us"][0]["id"], m["players"]["them"][0]["id"]
    first, second, third = rallies_of(coach, m["id"])
    assert all(e["hitter_id"] is None for e in first["events"])

    out = coach.patch(f"/rallies/{first['id']}", {"winner": "them"}).json()["rallies"]
    assert [e["hitter_id"] for e in out[1]["events"]] == [them, us, them, us]       # they won, so they serve
    assert all(e["hitter_id"] is None for e in out[0]["events"])                     # who served the first rally is still open
    assert out[1]["winner"] is None

    out = coach.patch(f"/events/{first['events'][0]['id']}", {"actor_player_id": us}).json()["rallies"]
    assert [e["hitter_id"] for e in out[0]["events"]] == [us, them, us, them]

    # changing the winner changes what follows from it
    out = coach.patch(f"/rallies/{first['id']}", {"winner": "us"}).json()["rallies"]
    assert [e["hitter_id"] for e in out[1]["events"]] == [us, them, us, them]

    # saying who served the third rally gives the winner of the second, tagged for checking
    out = coach.patch(f"/events/{third['events'][0]['id']}", {"actor_player_id": them}).json()["rallies"]
    assert out[1]["winner"] == "them" and any("check" in t for t in out[1]["tags"])
    # "not recorded" chosen by a person stays
    out = coach.patch(f"/rallies/{second['id']}", {"winner": "us"}).json()["rallies"]
    assert any("did not win the rally before" in t for t in out[2]["tags"])
    out = coach.patch(f"/rallies/{second['id']}", {"winner": "unknown"}).json()["rallies"]
    assert out[1]["winner"] is None

    # a hitter a person set is never replaced, and correcting only the shot type keeps the order alive
    fixed = out[0]["events"][1]
    out = coach.patch(f"/events/{fixed['id']}", {"actor_player_id": us}).json()["rallies"]
    assert [e["hitter_id"] for e in out[0]["events"]] == [us, us, them, us]
    stats = coach.get(f"/matches/{m['id']}/metrics").json()["values"]
    assert stats["teams"]["us"]["serve_win_rate"]["n"] == 1 and stats["partner_spacing"]["us"]["mean_m"] is None


def test_a_removed_shot_moves_the_turns(coach, perception, worker, tmp_path):
    m = singles_match(coach, perception, worker, tmp_path)
    us, them = m["players"]["us"][0]["id"], m["players"]["them"][0]["id"]
    first = rallies_of(coach, m["id"])[0]
    coach.patch(f"/events/{first['events'][0]['id']}", {"actor_player_id": us})
    out = coach.delete(f"/events/{first['events'][1]['id']}").json()["rallies"]          # it was a bounce
    assert [e["hitter_id"] for e in out[0]["events"]] == [us, them, us]


def test_shots_added_by_hand_without_a_hitter_are_filled_in(coach):
    m = coach.new_match(**ONE_EACH)
    us, them = m["players"]["us"][0]["id"], m["players"]["them"][0]["id"]
    ids = [coach.post(f"/matches/{m['id']}/rallies", {"start_ms": s, "end_ms": s + 4000}).json()["id"] for s in (0, 6000)]
    for s in (0, 6000):
        for i, cls in enumerate(("serve", "return", "drive")):
            coach.post(f"/matches/{m['id']}/events", {"timestamp_ms": s + 100 + 1000 * i, "shot_class": cls})
    for winner, hits in (("them", [them, us, them]), ("us", [us, them, us])):      # changing one's mind works too
        out = coach.patch(f"/rallies/{ids[0]}", {"winner": winner}).json()["rallies"]
        assert [e["hitter_id"] for e in out[1]["events"]] == hits
    assert coach.get(f"/matches/{m['id']}/metrics").json()["values"]["sample"]["shots_with_hitter"] == 3


def test_doubles_is_left_to_its_own_rules(coach, perception, worker, video):
    m = coach.new_match()
    rallies = [{"start_ms": s, "end_ms": s + 4000, "confidence": 0.6, "model_version": "a"} for s in (0, 5000)]
    events = [{"timestamp_ms": r["start_ms"] + 50 + 1000 * i, "shot_class": "unknown", "actor_track_id": None, "confidence": 0.5, "image_xy": None,
               "model_version": "a"} for r in rallies for i in range(4)]
    perception.result = perception_result(4, rallies, events)
    coach.upload(m["id"], video)
    worker.run_once()
    assert perception.singles == [False]
    first = rallies_of(coach, m["id"])[0]
    out = coach.patch(f"/rallies/{first['id']}", {"winner": "us"}).json()["rallies"]
    assert all(e["hitter_id"] is None for r in out for e in r["events"])


def test_singles_kitchen_line_needs_one_player():
    import numpy as np
    from pbapi.analytics.engine import MatchData, PlayerRef, RallyRec, ShotRec, compute
    from pbml import court

    at_net = np.array([[t, 0.0, court.NET_Y_M - 2.5] for t in range(0, 4000, 100)])
    deep = np.array([[t, 0.0, court.COURT_LENGTH_M] for t in range(0, 4000, 100)])
    data = MatchData(players=[PlayerRef("A", "A", "us", 0), PlayerRef("C", "C", "them", 0)], rallies=[RallyRec("r", 0, 4000)],
                     shots=[ShotRec("s", 1000, "serve", "r", "A")], positions={"A": at_net, "C": deep}, calibration_quality="good", singles=True)
    values, facts = compute(data)
    assert facts[0].kitchen == {"us": True, "them": False}
    data.singles = False
    assert compute(data)[1][0].kitchen == {"us": None, "them": None}


def test_profiles_never_mix_singles_and_doubles(coach):
    def played(n: int, winner: str, **over):
        m = coach.new_match(**over)
        for i in range(n):
            assert coach.post(f"/matches/{m['id']}/rallies", {"start_ms": i * 10_000, "end_ms": i * 10_000 + 5000, "winner": winner}).status_code == 201
    played(10, "us", **ONE_EACH)
    played(12, "them")
    played(12, "them")
    ana = next(p for p in coach.get(f"/workspaces/{coach.ws}/players").json() if p["name"] == "Ana Lim")
    both = coach.get(f"/players/{ana['id']}/profile").json()
    assert both["kind"] == "doubles" and both["kinds"] == {"singles": 1, "doubles": 2} and both["totals"]["rally_win_rate"] == 0.0
    alone = coach.get(f"/players/{ana['id']}/profile?kind=singles").json()
    assert alone["totals"]["rallies_decided"] == 10 and alone["totals"]["rally_win_rate"] == 100.0 and len(alone["matches"]) == 1
    assert coach.get(f"/players/{ana['id']}/profile?kind=triples").status_code == 422
