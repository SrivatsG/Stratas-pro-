from __future__ import annotations

import numpy as np
import pytest
from pbml import court

from pbapi.analytics import glossary, insights
from pbapi.analytics.engine import MatchData, PlayerRef, RallyRec, ShotRec, compute, position_at, wilson, zone_of

C = glossary.constants()
NET = court.NET_Y_M
PLAYERS = [PlayerRef("a", "Ana", "us", 0), PlayerRef("b", "Ben", "us", 1), PlayerRef("c", "Cy", "them", 0), PlayerRef("d", "Di", "them", 1)]


def still(x: float, y: float, t0: int = 0, t1: int = 600_000, step: int = 100) -> np.ndarray:
    t = np.arange(t0, t1, step, dtype=np.float64)
    return np.stack([t, np.full_like(t, x), np.full_like(t, y)], axis=1)


def test_zone_of_uses_the_players_own_left_and_right():
    assert zone_of(-1.0, NET - 2.0, C) == "kitchenL"
    assert zone_of(-1.0, NET + 2.0, C) == "kitchenR"            # far side: the same court x is the player's right
    assert zone_of(1.0, 0.2, C) == "baselineR" and zone_of(1.0, court.COURT_LENGTH_M - 0.2, C) == "baselineL"
    assert zone_of(0.5, NET - 4.0, C) == "transitionR"
    assert zone_of(0.5, -1.0, C) == "baselineR"                 # behind the baseline still counts as baseline
    assert zone_of(0.1, NET - C["kitchen_zone_m"], C) == "kitchenR" and zone_of(0.1, NET - C["kitchen_zone_m"] - 0.01, C) == "transitionR"


def test_position_at_interpolates_and_respects_gaps():
    track = np.array([[0, 0.0, 0.0], [100, 1.0, 2.0], [5000, 3.0, 3.0]])
    assert position_at(track, 50, 400) == pytest.approx((0.5, 1.0))
    assert position_at(track, 100, 400) == pytest.approx((1.0, 2.0))
    assert position_at(track, 300, 400) == pytest.approx((1.0, 2.0))       # inside a long gap: nearest sample, not a blend
    assert position_at(track, 2500, 400) is None                           # too far from any sample
    assert position_at(track, 5300, 400) == pytest.approx((3.0, 3.0)) and position_at(track, 5500, 400) is None
    assert position_at(track, -300, 400) == pytest.approx((0.0, 0.0)) and position_at(track, -500, 400) is None
    assert position_at(None, 0, 400) is None and position_at(np.zeros((0, 3)), 0, 400) is None


def test_wilson_interval():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi and lo == pytest.approx(0.2693, abs=1e-3) and hi == pytest.approx(0.7307, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0 and wilson(0, 10)[0] == 0.0
    assert wilson(50, 100)[1] - wilson(50, 100)[0] < wilson(5, 10)[1] - wilson(5, 10)[0]


def test_empty_match_is_all_insufficient_not_an_error():
    values, facts = compute(MatchData(players=PLAYERS, rallies=[], shots=[]))
    assert facts == [] and values["sample"]["rallies"] == 0 and values["match_flow"]["duration_ms"] is None
    assert all(row["insufficient"] for row in values["head_to_head"])
    assert values["shot_distribution"]["all"]["total"] == 0 and values["shot_distribution"]["all"]["unknown_share"] is None
    assert values["contact_zones"]["us"]["all"]["n_contacts"] == 0 and values["occupancy"]["players"] == {}
    assert insights.generate(MatchData(players=PLAYERS, rallies=[], shots=[]), facts) == []


def _rally(i: int, winner: str | None, classes: list[str], hitters: list[str], start: int | None = None) -> tuple[RallyRec, list[ShotRec]]:
    start = i * 20_000 if start is None else start
    shots = [ShotRec(id=f"r{i}s{k}", t_ms=start + 500 + 1200 * k, shot_class=c, rally_id=f"r{i}", player_id=h) for k, (c, h) in enumerate(zip(classes, hitters))]
    return RallyRec(id=f"r{i}", start_ms=start, end_ms=start + 500 + 1200 * len(classes), winner=winner), shots


def test_hand_counted_match():
    """Four rallies small enough to count by hand."""
    plan = [
        ("us", ["serve", "return", "drop", "dink", "dink"], ["a", "c", "b", "d", "a"]),
        ("them", ["serve", "return", "drive"], ["a", "d", "b"]),
        ("us", ["serve", "return", "drop", "unknown"], ["c", "a", "d", None]),
        (None, ["serve", "return"], ["c", "b"]),
    ]
    rallies, shots = [], []
    for i, (winner, classes, hitters) in enumerate(plan):
        r, s = _rally(i, winner, classes, hitters)
        rallies.append(r)
        shots += s
    rallies[1].ended_by = "error"
    positions = {"a": still(-1.5, NET - 2.5), "b": still(1.5, NET - 2.5), "c": still(1.5, NET + 6.0), "d": still(-1.5, NET + 2.5)}
    values, facts = compute(MatchData(players=PLAYERS, rallies=rallies, shots=shots, positions=positions, calibration_quality="good"))

    assert values["sample"] | {} == values["sample"] and values["sample"]["rallies"] == 4 and values["sample"]["shots"] == 14
    assert values["sample"]["shots_with_hitter"] == 13 and values["sample"]["shots_located"] == 13
    flow = values["match_flow"]
    assert (flow["won"], flow["lost"], flow["unknown_winner"], flow["final_margin"]) == (2, 1, 1, 1)
    assert [f["margin"] for f in flow["flow"]] == [1, 0, 1, 1]
    assert flow["duration_ms"]["max"] == 6500 and flow["shots_per_rally"]["max"] == 5

    us, them = values["teams"]["us"], values["teams"]["them"]
    assert (us["serve_win_rate"]["successes"], us["serve_win_rate"]["n"]) == (1, 2)           # rallies 0 and 1
    assert (us["return_win_rate"]["successes"], us["return_win_rate"]["n"]) == (1, 1)         # rally 2; rally 3 has no winner
    assert (them["serve_win_rate"]["successes"], them["serve_win_rate"]["n"]) == (0, 1)
    assert (us["third_shot_drop_share"]["successes"], us["third_shot_drop_share"]["n"]) == (1, 2)
    assert (them["third_shot_drop_share"]["successes"], them["third_shot_drop_share"]["n"]) == (1, 1)
    assert us["kitchen_established"]["successes"] == 4 and us["kitchen_established"]["n"] == 4  # both always at the line
    assert them["kitchen_established"]["successes"] == 0                                        # c stays at the baseline
    assert us["error_ended"]["value"] == 1 and them["error_ended"]["value"] == 0
    assert us["serve_win_rate"]["insufficient"] is True                                         # 2 rallies is below the minimum

    dist = values["shot_distribution"]
    assert {r["cls"]: r["count"] for r in dist["all"]["rows"]} == {"serve": 4, "return": 4, "dink": 2, "drive": 1, "drop": 2, "unknown": 1}
    assert dist["all"]["unknown_share"] == pytest.approx(7.1) and dist["us"]["total"] == 7 and dist["them"]["total"] == 6
    assert values["dinks_per_rally"]["us"]["value"] == 0.2 and values["dinks_per_rally"]["them"]["value"] == 0.2

    zones = values["contact_zones"]
    # us contacts: a (left) hits 4 times, b (right) 3 times, all from the kitchen line
    assert zones["us"]["all"]["counts"] == {"kitchenL": 4, "kitchenR": 3, "transitionL": 0, "transitionR": 0, "baselineL": 0, "baselineR": 0}
    assert zones["them"]["all"]["counts"]["baselineL"] == 3 and zones["them"]["all"]["counts"]["kitchenR"] == 3
    assert zones["us"]["won"]["n_rallies"] == 2 and zones["us"]["lost"]["n_contacts"] == 2
    assert values["partner_spacing"]["us"]["mean_m"] == 3.0 and values["partner_spacing"]["us"]["n"] == 14

    ana = next(p for p in values["players"] if p["id"] == "a")
    assert ana["shots"] == 4 and ana["shot_counts"] == {"serve": 2, "return": 1, "dink": 1} and ana["zone_counts"] == {"kitchenL": 4}
    occ = values["occupancy"]["players"]["a"]
    assert sum(sum(row) for row in occ["grid"]) == pytest.approx(1.0, abs=0.01) and occ["kitchen_share"] == 100.0
    assert len(occ["grid"]) == values["occupancy"]["rows"] and len(occ["grid"][0]) == values["occupancy"]["cols"]


def test_no_positions_without_calibration_means_not_located():
    r, shots = _rally(0, "us", ["serve", "return", "drop"], ["a", "c", "b"])
    values, _ = compute(MatchData(players=PLAYERS, rallies=[r], shots=shots))
    assert values["sample"]["shots_located"] == 0 and values["teams"]["us"]["kitchen_established"]["n"] == 0
    assert values["contact_zones"]["us"]["all"]["insufficient"] and values["partner_spacing"]["us"]["mean_m"] is None


def test_event_court_position_beats_the_track():
    r, shots = _rally(0, "us", ["serve"], ["a"])
    shots[0].court_xy = (2.0, 0.1)
    values, facts = compute(MatchData(players=PLAYERS, rallies=[r], shots=shots, positions={"a": still(-1.5, NET - 2.5)}, calibration_quality="good"))
    assert facts[0].contacts == [("us", "baselineR", "r0s0")]


def test_shots_without_rally_id_are_placed_by_time():
    r, shots = _rally(0, "us", ["serve", "return"], ["a", "c"])
    for s in shots:
        s.rally_id = None
    stray = ShotRec(id="x", t_ms=900_000, shot_class="dink", player_id="a")
    values, facts = compute(MatchData(players=PLAYERS, rallies=[r], shots=shots + [stray]))
    assert facts[0].n_shots == 2 and values["sample"]["shots_outside_rallies"] == 1


def _pattern_match(n: int, win_up: float, win_back: float) -> MatchData:
    """n rallies where we are at the kitchen line (a, b up) and n where b stays back, with given win rates."""
    rallies, shots, a_pts, b_pts = [], [], [], []
    for i in range(2 * n):
        up = i < n
        k = i if up else i - n
        winner = "us" if k < round((win_up if up else win_back) * n) else "them"
        r, s = _rally(i, winner, ["serve", "return", "drop", "dink", "dink", "dink"], ["a", "c", "b", "d", "a", "c"])
        rallies.append(r)
        shots += s
        a_pts.append(still(-1.5, NET - 2.5, r.start_ms, r.end_ms + 100))
        b_pts.append(still(1.5, NET - 2.5 if up else 0.3, r.start_ms, r.end_ms + 100))
    positions = {"a": np.concatenate(a_pts), "b": np.concatenate(b_pts), "c": still(1.5, NET + 2.5), "d": still(-1.5, NET + 2.5)}
    return MatchData(players=PLAYERS, rallies=rallies, shots=shots, positions=positions, calibration_quality="good")


def test_kitchen_insight_fires_with_exact_counts():
    data = _pattern_match(40, 0.75, 0.40)
    values, facts = compute(data)
    card = next(i for i in insights.generate(data, facts) if i["key"] == "kitchen_outcome")
    assert "75% (30 of 40)" in card["statement"] and "40% (16 of 40)" in card["statement"]
    assert card["confidence"] == "high" and card["sample"] == {"matches": 1, "rallies": 80, "events": 480}
    numbers = card["evidence"]["rally_numbers"]
    assert 1 <= len(numbers) <= 4 and all(n > 40 for n in numbers)                         # evidence: lost rallies from the weaker group
    assert "Association only" in card["caveats"] and "Kitchen line established" in card["metric_definition"]
    assert glossary.metric_version() in card["generation_version"]


def test_insights_stay_silent_on_small_samples_or_small_gaps():
    for n, up, back in ((6, 0.83, 0.17), (40, 0.55, 0.45)):   # too few rallies; too small a difference
        data = _pattern_match(n, up, back)
        _, facts = compute(data)
        assert "kitchen_outcome" not in [i["key"] for i in insights.generate(data, facts)]


def test_poor_calibration_caps_confidence_and_is_stated():
    data = _pattern_match(40, 0.75, 0.40)
    data.calibration_quality = "fair"
    _, facts = compute(data)
    card = next(i for i in insights.generate(data, facts) if i["key"] == "kitchen_outcome")
    assert card["confidence"] == "medium" and "calibration quality is fair" in card["caveats"]


def test_unverified_share_is_stated():
    data = _pattern_match(40, 0.75, 0.40)
    for s in data.shots[:100]:
        s.provenance = "model_candidate"
    _, facts = compute(data)
    card = insights.generate(data, facts)[0]
    assert "100 of 480 shots are model candidates" in card["caveats"]


def test_glossary_file_is_complete():
    data = glossary.load_glossary()
    ids = {m["id"] for m in data["metrics"]}
    values, _ = compute(_pattern_match(10, 0.5, 0.5))
    assert {row["id"] for row in values["head_to_head"]} <= ids                            # every number shown has a definition
    for key in ("kitchen_established", "contact_zone", "win_rate_by_length", "third_shot_drop_share", "serve_win_rate"):
        assert key in ids
    assert values["metric_version"] == data["version"]
    with pytest.raises(KeyError):
        glossary.definition("made_up_metric")


def test_simulated_match_totals_are_consistent(app, coach, sim_match):
    values = coach.get(f"/matches/{sim_match}/metrics").json()["values"]
    flow = values["match_flow"]
    assert flow["won"] + flow["lost"] + flow["unknown_winner"] == flow["rally_count"] == len(flow["flow"])
    dist = values["shot_distribution"]
    assert sum(r["count"] for r in dist["all"]["rows"]) == dist["all"]["total"] == values["sample"]["shots"]
    assert dist["us"]["total"] + dist["them"]["total"] == values["sample"]["shots_with_hitter"]
    assert values["sample"]["shots_located"] <= values["sample"]["shots_with_hitter"] <= values["sample"]["shots"]
    for team in ("us", "them"):
        shares = values["contact_zones"][team]["all"]["shares"]
        assert abs(sum(shares.values()) - 100) < 0.6
        assert sum(values["contact_zones"][team]["all"]["counts"].values()) == values["contact_zones"][team]["all"]["n_contacts"]
    assert values["quality"]["calibration"] == "good" and values["quality"]["players_tracked"] == 4
    assert sum(p["shots"] for p in values["players"]) == values["sample"]["shots_with_hitter"]


def test_dink_count_is_insufficient_when_rally_shots_are_untyped():
    """Serve and return typed, the rest unknown (no shot model yet): 0 dinks must not read as 'no dinks were played'."""
    rallies, shots = [], []
    for i in range(12):
        r, s = _rally(i, "us", ["serve", "return", "unknown", "unknown", "unknown"], ["a", "c", None, None, None])
        rallies.append(r)
        shots += s
    values, _ = compute(MatchData(players=PLAYERS, rallies=rallies, shots=shots))
    assert values["dinks_per_rally"]["us"]["value"] == 0 and values["dinks_per_rally"]["us"]["insufficient"] is True
    row = next(r for r in values["head_to_head"] if r["id"] == "dinks_per_rally")
    assert row["insufficient"] is True
