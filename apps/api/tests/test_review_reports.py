from __future__ import annotations

import csv
import io
import json

from sqlalchemy import select

from conftest import Session
from pbapi.models import Correction, Event, InsightFeedback, MetricSnapshot
from pbapi.simulate import IMAGE_H, IMAGE_W, landmarks_px


# ---------- calibration ----------

def test_calibration_quality_and_errors(coach, calibration_body):
    match = coach.new_match()
    path = f"/matches/{match['id']}/calibration"
    assert coach.get(path).json()["calibration"] is None and len(coach.get(path).json()["landmarks"]) == 12

    good = coach.put(path, calibration_body).json()
    assert good["calibration"]["quality"] == "good" and good["calibration"]["n_points"] == 12 and good["calibration"]["mean_m"] < 0.01
    assert len(good["calibration"]["lines"]) == 9 and good["calibration"]["source"] == "manual"

    four = {k: v for k, v in list(landmarks_px().items())[:4]}
    fair = coach.put(path, calibration_body | {"landmarks": four}).json()
    assert fair["calibration"]["quality"] == "fair" and "Fewer than 6" in fair["fit"]["notes"][0]

    moved = landmarks_px()
    moved["far_centre_baseline"] = [moved["far_centre_baseline"][0] + 90, moved["far_centre_baseline"][1] + 40]
    flagged = coach.put(path, calibration_body | {"landmarks": moved}).json()
    assert flagged["fit"]["outliers"] == ["far_centre_baseline"] and flagged["calibration"]["quality"] != "good"

    three = {k: v for k, v in list(landmarks_px().items())[:3]}
    assert coach.put(path, calibration_body | {"landmarks": three}).status_code == 422
    line = {k: landmarks_px()[k] for k in ("near_left_corner", "near_centre_baseline", "near_right_corner")} | {"far_left_corner": [400.0, 668.0]}
    r = coach.put(path, calibration_body | {"landmarks": line})
    assert r.status_code == 422 and "court plane" in r.json()["detail"]
    assert coach.put(path, calibration_body | {"landmarks": {"centre_spot": [1, 2]} | four}).status_code == 422
    # only the newest calibration is active
    assert coach.get(path).json()["calibration"]["id"] == flagged["calibration"]["id"]


def test_positions_need_calibration(coach, sim_match):
    data = coach.get(f"/matches/{sim_match}/positions", params={"from_ms": 0, "to_ms": 5000}).json()
    assert data["calibrated"] and len(data["tracks"]) == 4
    track = data["tracks"][0]
    assert len(track["points"]) == len(track["court"]) and 45 <= len(track["points"]) <= 51
    assert all(-5 < x < 5 and -4 < y < 18 for x, y in track["court"])
    assert data["image"] == {"width": IMAGE_W, "height": IMAGE_H}


# ---------- rallies and shots ----------

def test_manual_tagging_flow(coach):
    match = coach.new_match()
    mid = match["id"]
    us0, them0 = match["players"]["us"][0]["id"], match["players"]["them"][0]["id"]
    assert coach.post(f"/matches/{mid}/rallies", {"start_ms": 5000, "end_ms": 4000}).status_code == 422
    r = coach.post(f"/matches/{mid}/rallies", {"start_ms": 1000, "end_ms": 9000, "winner": "us", "ended_by": "winner", "game": 1})
    assert r.status_code == 201
    rally = r.json()["rallies"][0]
    assert rally["number"] == 1 and rally["provenance"] == "human_label" and rally["annotation_status"] == "verified"
    assert coach.post(f"/matches/{mid}/rallies", {"start_ms": 8000, "end_ms": 12000}).status_code == 409     # overlap
    coach.post(f"/matches/{mid}/rallies", {"start_ms": 12000, "end_ms": 20000, "winner": "them"})

    for t, cls, who in ((1200, "serve", us0), (2600, "return", them0), (4100, "drop", us0), (15000, "serve", them0)):
        assert coach.post(f"/matches/{mid}/events", {"timestamp_ms": t, "shot_class": cls, "actor_player_id": who}).status_code == 201
    assert coach.post(f"/matches/{mid}/events", {"timestamp_ms": 100, "shot_class": "smash"}).status_code == 422
    assert coach.post(f"/matches/{mid}/events", {"timestamp_ms": 100, "actor_player_id": "someone-else"}).status_code == 422
    loose = coach.post(f"/matches/{mid}/events", {"timestamp_ms": 30000, "shot_class": "dink"}).json()
    data = coach.get(f"/matches/{mid}/rallies").json()
    assert [len(r["events"]) for r in data["rallies"]] == [3, 1] and len(data["events_outside_rallies"]) == 1

    # moving a boundary re-attaches shots and updates duration and metrics
    first = data["rallies"][0]
    edited = coach.patch(f"/rallies/{first['id']}", {"end_ms": 3000}).json()["rallies"][0]
    assert edited["duration_ms"] == 2000 and len(edited["events"]) == 2
    metrics = coach.get(f"/matches/{mid}/metrics").json()["values"]
    assert metrics["sample"]["rallies"] == 2 and metrics["sample"]["shots"] == 3 and metrics["sample"]["shots_outside_rallies"] == 2
    assert metrics["match_flow"]["duration_ms"]["max"] == 8000
    assert coach.patch(f"/rallies/{first['id']}", {"end_ms": 13000}).status_code == 409                       # would overlap the next rally

    assert coach.delete(f"/events/{loose['id']}").status_code == 200
    assert coach.delete(f"/rallies/{data['rallies'][1]['id']}").status_code == 200
    after = coach.get(f"/matches/{mid}/rallies").json()
    assert len(after["rallies"]) == 1 and len(after["events_outside_rallies"]) == 2
    assert coach.patch(f"/rallies/{data['rallies'][1]['id']}", {"winner": "us"}).status_code == 404


def test_corrections_keep_the_original(coach, sim_match, app):
    rallies = coach.get(f"/matches/{sim_match}/rallies").json()["rallies"]
    shot = next(e for r in rallies for e in r["events"] if e["provenance"] == "model_candidate" and e["shot_class"] not in ("unknown", "lob"))
    before = coach.get(f"/matches/{sim_match}/metrics").json()
    was = shot["shot_class"]

    r = coach.patch(f"/events/{shot['id']}", {"shot_class": "lob", "reason": "clear on replay"})
    assert r.status_code == 200
    updated = next(e for rl in r.json()["rallies"] for e in rl["events"] if e["id"] == shot["id"])
    assert updated["shot_class"] == "lob" and updated["provenance"] == "coach_corrected" and updated["annotation_status"] == "verified"
    assert updated["original"]["shot_class"] == was and updated["confidence"] == shot["confidence"]

    # a second correction: the first inferred value is still the original
    coach.patch(f"/events/{shot['id']}", {"shot_class": "drive"})
    with app.state.session_factory() as db:
        assert db.get(Event, shot["id"]).original["shot_class"] == was
        rows = db.execute(select(Correction).where(Correction.object_id == shot["id"]).order_by(Correction.created_at)).scalars().all()
        assert [(json.loads(c.original_value), json.loads(c.corrected_value)) for c in rows] == [(was, "lob"), ("lob", "drive")]
        assert rows[0].user_id == coach.user["id"] and rows[0].reason == "clear on replay" and rows[0].review_status == "pending"

    after = coach.get(f"/matches/{sim_match}/metrics").json()
    assert after["snapshot_id"] != before["snapshot_id"]                                    # dependent metrics were recomputed
    assert after["values"]["sample"]["shots_corrected"] == before["values"]["sample"]["shots_corrected"] + 1
    listed = coach.get(f"/matches/{sim_match}/corrections").json()
    assert listed[0]["user_name"] == "Coach" and listed[0]["object_id"] == shot["id"]

    # verify without changing, "cannot determine", and clearing the hitter
    other = next(e for r in rallies for e in r["events"] if e["annotation_status"] == "needs_review" and e["shot_class"] != "unknown")
    v = coach.patch(f"/events/{other['id']}", {"verified": True}).json()
    kept = next(e for rl in v["rallies"] for e in rl["events"] if e["id"] == other["id"])
    assert kept["provenance"] == "coach_verified" and kept["shot_class"] == other["shot_class"]
    c = coach.patch(f"/events/{other['id']}", {"cannot_determine": True}).json()
    unknown = next(e for rl in c["rallies"] for e in rl["events"] if e["id"] == other["id"])
    assert unknown["shot_class"] == "unknown" and unknown["annotation_status"] == "verified"

    # review-queue decision on a correction
    assert coach.patch(f"/corrections/{listed[0]['id']}", {"review_status": "accepted"}).json()["review_status"] == "accepted"


def test_rally_correction_and_identity_change(coach, sim_match, app):
    data = coach.get(f"/matches/{sim_match}/rallies").json()["rallies"]
    rally = next(r for r in data if r["winner"] == "us")
    won_before = coach.get(f"/matches/{sim_match}/metrics").json()["values"]["match_flow"]["won"]
    r = coach.patch(f"/rallies/{rally['id']}", {"winner": "them", "ended_by": "error"}).json()
    changed = next(x for x in r["rallies"] if x["id"] == rally["id"])
    assert changed["winner"] == "them" and changed["original"] == {"start_ms": rally["start_ms"], "end_ms": rally["end_ms"]}
    assert coach.get(f"/matches/{sim_match}/metrics").json()["values"]["match_flow"]["won"] == won_before - 1
    cleared = coach.patch(f"/rallies/{rally['id']}", {"winner": "unknown"}).json()
    assert next(x for x in cleared["rallies"] if x["id"] == rally["id"])["winner"] is None
    assert coach.patch(f"/rallies/{rally['id']}", {"bookmarked": True}).json()["rallies"][rally["number"] - 1]["bookmarked"] is True

    tracks = coach.get(f"/matches/{sim_match}/tracks").json()
    located = coach.get(f"/matches/{sim_match}/metrics").json()["values"]["sample"]["shots_located"]
    assert coach.patch(f"/tracks/{tracks[0]['id']}", {"match_player_id": None}).status_code == 200
    assert coach.get(f"/matches/{sim_match}/metrics").json()["values"]["sample"]["shots_located"] < located
    assert coach.patch(f"/tracks/{tracks[0]['id']}", {"match_player_id": "not-a-player"}).status_code == 422
    with app.state.session_factory() as db:
        assert db.execute(select(Correction).where(Correction.object_type == "track")).scalars().first().field == "match_player_id"


def test_review_queue_orders_by_uncertainty(coach, sim_match):
    queue = coach.get(f"/workspaces/{coach.ws}/review-queue").json()
    assert queue["items"] and queue["pending_corrections"] >= 0
    confidences = [i["confidence"] for i in queue["items"]]
    assert confidences == sorted(confidences)
    assert {i["why"] for i in queue["items"]} <= {"class unknown", "hitter unknown", "low confidence", "uncertain boundaries"}


# ---------- insights, feedback, report, exports ----------

def test_insight_cards_carry_the_full_contract(coach, sim_match, app):
    insights = coach.get(f"/matches/{sim_match}/insights").json()
    rally_ids = {r["id"] for r in coach.get(f"/matches/{sim_match}/rallies").json()["rallies"]}
    for card in insights:
        assert card["statement"] and card["metric_definition"] and card["caveats"] and card["generation_version"]
        assert card["confidence"] in {"high", "medium", "low"} and card["sample"]["rallies"] > 0
        assert card["evidence"]["rally_ids"] and set(card["evidence"]["rally_ids"]) <= rally_ids
        assert "Single match" in card["caveats"]
        for banned in ("caused", "because", "bad at", "always", "never"):
            assert banned not in card["statement"].lower()
    if not insights:
        return
    card = insights[0]
    assert coach.post(f"/insights/{card['id']}/feedback", {"rating": "great"}).status_code == 422
    assert coach.post(f"/insights/{card['id']}/feedback", {"rating": "useful"}).json()["rating"] == "useful"
    assert coach.post(f"/insights/{card['id']}/feedback", {"rating": "not_useful", "comment": "sample too small"}).status_code == 200
    noted = coach.patch(f"/insights/{card['id']}", {"coach_note": "Drill this on Thursday"}).json()
    assert noted["coach_note"] == "Drill this on Thursday"
    # a recompute keeps the note and the feedback, and feedback is not ground truth
    snapshot_before = coach.get(f"/matches/{sim_match}/metrics").json()["values"]
    coach.post(f"/matches/{sim_match}/metrics/recompute")
    again = next(i for i in coach.get(f"/matches/{sim_match}/insights").json() if i["id"] == card["id"])
    assert again["coach_note"] == "Drill this on Thursday" and again["feedback"] == {"rating": "not_useful", "comment": "sample too small"}
    assert coach.get(f"/matches/{sim_match}/metrics").json()["values"] == snapshot_before
    with app.state.session_factory() as db:
        assert len(db.execute(select(InsightFeedback)).scalars().all()) == 1                 # one row per user, updated in place
        assert len(db.execute(select(MetricSnapshot).where(MetricSnapshot.is_current.is_(True))).scalars().all()) == 1
    rejected = coach.patch(f"/insights/{card['id']}", {"status": "rejected"}).json()
    assert rejected["status"] == "rejected"
    assert card["id"] not in [i["id"] for i in coach.get(f"/matches/{sim_match}/report").json()["insights"]]


def test_report_has_lineage_and_glossary(coach, sim_match):
    report = coach.get(f"/matches/{sim_match}/report", params={"record": True}).json()
    lineage = report["lineage"]
    assert lineage["pipeline_version"] and lineage["metric_version"] == report["metrics"]["metric_version"] and lineage["schema_version"]
    assert lineage["model_versions"] and lineage["run_id"]
    assert {g["id"] for g in report["glossary"]} >= {"rally_count", "shot_distribution", "contact_zone", "kitchen_established"}
    assert all(g["definition"] and g["caveats"] for g in report["glossary"])
    assert len(report["rallies"]) == report["metrics"]["values"]["sample"]["rallies"]
    assert "not a referee" in report["notice"]
    audit = coach.get(f"/matches/{sim_match}/history").json()
    assert any(a["action"] == "report.exported" for a in audit)


def test_csv_exports(coach, sim_match):
    r = coach.get(f"/matches/{sim_match}/export/events.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv") and "attachment" in r.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r.text)))
    metrics = coach.get(f"/matches/{sim_match}/metrics").json()
    assert len(rows) == metrics["values"]["sample"]["shots"]
    assert rows[0]["shot_class"] == "serve" and rows[0]["shot_index"] == "1" and rows[0]["metric_version"] == metrics["metric_version"]
    assert rows[0]["pipeline_version"] and rows[0]["hitter"] in {"Ana Lim", "Ben Roy", "Cy Dale", "Di Fox"}
    rallies = list(csv.DictReader(io.StringIO(coach.get(f"/matches/{sim_match}/export/rallies.csv").text)))
    assert len(rallies) == metrics["values"]["sample"]["rallies"] and {"winner", "ended_by", "schema_version"} <= rallies[0].keys()
    assert coach.get(f"/matches/{sim_match}/export/secrets.csv").status_code == 404


def test_label_export_needs_opt_in(coach, sim_match):
    assert coach.get(f"/matches/{sim_match}/labels").status_code == 403
    assert coach.patch(f"/workspaces/{coach.ws}", {"training_opt_in": True}).json()["training_opt_in"] is True
    labels = coach.get(f"/matches/{sim_match}/labels").json()
    assert labels["item_id"] == sim_match and labels["rallies"] and labels["events"]
    assert all(e["shot_class"] and e["shot_index"] >= 1 for e in labels["events"])
    from pbml.datasets import SequenceItem
    item = SequenceItem.model_validate(labels)                                            # the training code can read it as is
    assert len(item.rallies) == len(labels["rallies"])
    audit = coach.get(f"/workspaces/{coach.ws}/audit").json()
    assert any(a["action"] == "labels.exported" for a in audit) and any(a["action"] == "workspace.updated" for a in audit)


def test_metric_glossary_endpoint(client):
    body = client.get("/api/v1/metrics/glossary").json()
    assert body["version"].startswith("metrics-") and len(body["metrics"]) >= 15
    assert all({"id", "name", "definition", "formula", "requires", "caveats", "min_sample"} <= m.keys() for m in body["metrics"])


def test_suppressing_a_metric(coach, sim_match):
    assert coach.patch(f"/matches/{sim_match}", {"suppressed_metrics": ["kitchen_established"]}).status_code == 200
    assert coach.get(f"/matches/{sim_match}/metrics").json()["suppressed"] == ["kitchen_established"]
    assert "kitchen_established" not in {g["id"] for g in coach.get(f"/matches/{sim_match}/report").json()["glossary"]}


# ---------- multi-match ----------

def test_profiles_and_scouting(client, app, tmp_path):
    from pbapi.models import Workspace
    from pbapi.seed import seed_demo
    from sqlalchemy import select as sel

    with app.state.session_factory() as db:
        result = seed_demo(db, app.state.storage, with_video=False)
        again = seed_demo(db, app.state.storage, with_video=False)
        assert result["created"] and not again["created"] and again["matches"] == 4      # seeding twice changes nothing
        ws = db.execute(sel(Workspace)).scalar_one().id
    from pbapi.seed import demo_credentials
    email, password = demo_credentials()
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    get = lambda path: client.get("/api/v1" + path, headers=headers).json()

    matches = get(f"/workspaces/{ws}/matches")
    assert len(matches) == 4 and all(m["is_sample"] for m in matches) and matches[0]["date"] >= matches[-1]["date"]
    players = get(f"/workspaces/{ws}/players")
    alex = next(p for p in players if p["name"] == "Alex Jensen")
    assert alex["matches"] == 4 and alex["is_own"]
    profile = get(f"/players/{alex['id']}/profile")
    assert profile["included_matches"] == 4 and not profile["insufficient"]
    assert profile["totals"]["rallies_decided"] > 100 and 0 < profile["totals"]["rally_win_rate"] < 100
    assert sum(r["count"] for r in profile["shot_mix"]) == profile["totals"]["shots"]
    assert abs(sum(profile["zones"].values()) - 100) < 0.6 and len(profile["trend"]) == 4

    opponents = get(f"/workspaces/{ws}/opponents")
    chen = next(o for o in opponents if o["title"] == "Chen / Park")
    wells = next(o for o in opponents if o["title"] == "Santos / Wells")
    assert chen["matches"] == 3 and not chen["insufficient"] and chen["tendencies"]
    for t in chen["tendencies"]:
        assert t["n"] > 0 and t["range"][0] <= t["value"] <= t["range"][1] and t["matches"] >= 2 and t["match_ids"]
    assert wells["matches"] == 1 and wells["insufficient"] and wells["tendencies"] == []   # one match: no scouting claims


def test_low_sample_match_is_excluded_from_profiles(coach):
    match = coach.new_match()
    coach.post(f"/matches/{match['id']}/rallies", {"start_ms": 0, "end_ms": 5000, "winner": "us"})
    player = coach.get(f"/workspaces/{coach.ws}/players").json()[0]
    profile = coach.get(f"/players/{player['id']}/profile").json()
    assert profile["insufficient"] and profile["included_matches"] == 0
    assert "only 1 rallies recorded" in profile["matches"][0]["flags"][0]
    other = Session(coach.client, "x@example.test")
    assert other.get(f"/players/{player['id']}/profile").status_code == 404


def test_items_accepted_in_bulk_are_not_training_labels(coach, app):
    """Bulk acceptance clears the queue (status verified) but keeps the machine's provenance: nobody watched those."""
    from pbapi.models import Event

    match = coach.new_match()
    ids = [coach.post(f"/matches/{match['id']}/rallies", {"start_ms": s, "end_ms": s + 5000}).json()["id"] for s in (0, 10_000)]
    for s in (0, 10_000):
        coach.post(f"/matches/{match['id']}/events", {"timestamp_ms": s + 100, "shot_class": "serve"})
    with app.state.session_factory() as db:
        shot = db.query(Event).filter(Event.rally_id == ids[1]).one()
        shot.provenance = "model_candidate"
        db.commit()
    coach.patch(f"/workspaces/{coach.ws}", {"training_opt_in": True})
    out = coach.get(f"/matches/{match['id']}/labels").json()
    assert [r["start_ms"] for r in out["rallies"]] == [0] and len(out["events"]) == 1
    assert out["labelled_spans"] is not None
