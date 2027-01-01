"""A winner worked out from the serving order is a suggestion: it counts only once a person confirms it."""

import csv
import io

import pytest

from conftest import perception_result
from pbapi.models import MetricSnapshot, Rally
from pbapi.serving import TAG_WINNER

RALLIES = [{"start_ms": 1000 * i, "end_ms": 1000 * i + 800, "confidence": 0.5, "model_version": "fake"} for i in (0, 1, 2)]


@pytest.fixture()
def guessed(app, coach, worker, perception, video):
    """A processed match whose first rally carries a guessed winner. Returns (match id, rally id)."""
    perception.result = perception_result(rallies=RALLIES)
    match_id = coach.new_match()["id"]
    coach.upload(match_id, video)
    worker.run_once()
    rally_id = coach.get(f"/matches/{match_id}/rallies").json()["rallies"][0]["id"]
    with app.state.session_factory() as db:
        rally = db.get(Rally, rally_id)
        rally.winner, rally.tags = "us", [TAG_WINNER]
        db.commit()
    coach.patch(f"/rallies/{rally_id}", {"game": 1})      # recomputes the numbers, decides nothing about the winner
    return match_id, rally_id


def won(coach, match_id: str) -> int:
    return coach.get(f"/matches/{match_id}/metrics").json()["values"]["match_flow"]["won"]


def first(coach, match_id: str) -> dict:
    return coach.get(f"/matches/{match_id}/rallies").json()["rallies"][0]


def test_a_guess_is_shown_but_not_counted(coach, guessed):
    match_id, _ = guessed
    assert first(coach, match_id)["winner"] == "us" and first(coach, match_id)["winner_guessed"]
    assert won(coach, match_id) == 0
    row = next(csv.DictReader(io.StringIO(coach.get(f"/matches/{match_id}/export/rallies.csv").text)))
    assert row["winner"] == "unknown" and row["winner_guess"] == "us"


@pytest.mark.parametrize("body", [{"verified": True}, {"winner": "us"}])
def test_confirming_makes_it_count(coach, guessed, body):
    match_id, rally_id = guessed
    assert coach.patch(f"/rallies/{rally_id}", body).status_code == 200
    rally = first(coach, match_id)
    assert rally["winner"] == "us" and not rally["winner_guessed"] and rally["annotation_status"] == "verified"
    assert TAG_WINNER not in rally["tags"] and won(coach, match_id) == 1


def test_a_confirmed_winner_survives_later_edits(coach, guessed):
    match_id, rally_id = guessed
    coach.patch(f"/rallies/{rally_id}", {"winner": "us"})
    coach.patch(f"/rallies/{rally_id}", {"end_ms": 700})       # works the serving order out again
    assert first(coach, match_id)["winner"] == "us" and won(coach, match_id) == 1


def test_undoing_the_verification_makes_it_a_guess_again(coach, guessed):
    match_id, rally_id = guessed
    coach.patch(f"/rallies/{rally_id}", {"verified": True})
    coach.patch(f"/rallies/{rally_id}", {"verified": False})
    assert first(coach, match_id)["winner_guessed"] and won(coach, match_id) == 0


def test_choosing_the_other_team_counts_at_once(coach, guessed):
    match_id, rally_id = guessed
    coach.patch(f"/rallies/{rally_id}", {"winner": "them"})
    assert not first(coach, match_id)["winner_guessed"]
    assert coach.get(f"/matches/{match_id}/metrics").json()["values"]["match_flow"]["lost"] == 1


def test_a_winner_entered_with_a_new_rally_is_kept(coach):
    """A hand-tagged winner is never replaced by what the serving order suggests."""
    match_id = coach.new_match()["id"]
    coach.post(f"/matches/{match_id}/rallies", {"start_ms": 0, "end_ms": 900, "winner": "them"})
    coach.post(f"/matches/{match_id}/rallies", {"start_ms": 1000, "end_ms": 1900, "winner": "us"})
    assert first(coach, match_id)["winner"] == "them" and not first(coach, match_id)["winner_guessed"]


def test_numbers_from_older_rules_are_worked_out_again_when_opened(app, coach, guessed):
    match_id, _ = guessed
    with app.state.session_factory() as db:
        row = db.query(MetricSnapshot).filter_by(match_id=match_id, is_current=True).one()
        row.metric_version, row.values = "metrics-0.1.0", {**row.values, "match_flow": {**row.values["match_flow"], "won": 1}}
        db.commit()
    assert won(coach, match_id) == 0
