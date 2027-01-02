"""Metrics, the glossary, insights with coach feedback, exports, multi-match profiles and scouting."""

from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pickleball_schemas import SCHEMA_VERSION
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import PIPELINE_VERSION, schemas, serializers, training_data
from ..analytics import glossary, service as analytics
from ..analytics.engine import SHOT_CLASSES, ZONES, pct
from ..db import iso, utcnow
from ..deps import audit, current_user, get_db, match_for, membership
from ..models import (Event, Insight, InsightFeedback, Match, MatchPlayer, MetricSnapshot, Player, ProcessingRun, Rally, User,
                      Workspace)
from .matches import latest_run, source_asset
from .review import _rally_list

router = APIRouter(tags=["insights"])

MIN_SCOUTING_MATCHES = 2
MIN_PROFILE_RALLIES = 10


# ---------- metrics ----------

@router.get("/metrics/glossary")
def metric_glossary() -> dict:
    return glossary.load_glossary()


def _metrics_payload(db: Session, match: Match) -> dict:
    snapshot = analytics.current_snapshot(db, match)
    return {"snapshot_id": snapshot.id, "metric_version": snapshot.metric_version, "computed_at": iso(snapshot.created_at),
            "comparable": snapshot.metric_version == glossary.metric_version(), "suppressed": match.suppressed_metrics or [],
            "values": snapshot.values}


@router.get("/matches/{match_id}/metrics")
def match_metrics(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    return _metrics_payload(db, match_for(db, user, match_id))


@router.post("/matches/{match_id}/metrics/recompute")
def recompute_metrics(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    match = match_for(db, user, match_id, "edit")
    analytics.recompute(db, match)
    db.commit()
    return _metrics_payload(db, match)


# ---------- insights ----------

def _insights(db: Session, match: Match, user: User) -> list[dict]:
    rows = list(db.execute(select(Insight).where(Insight.match_id == match.id, Insight.status != "stale").order_by(Insight.created_at)).scalars())
    mine = {f.insight_id: f for f in db.execute(select(InsightFeedback).where(InsightFeedback.match_id == match.id,
                                                                              InsightFeedback.user_id == user.id)).scalars()}
    order = {"high": 0, "medium": 1, "low": 2}
    rows.sort(key=lambda i: (i.status != "active", order.get(i.confidence, 3)))
    return [serializers.insight(i, {"rating": mine[i.id].rating, "comment": mine[i.id].comment} if i.id in mine else None) for i in rows]


@router.get("/matches/{match_id}/insights")
def list_insights(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    match = match_for(db, user, match_id)
    analytics.current_snapshot(db, match)
    return _insights(db, match, user)


def _insight(db: Session, user: User, insight_id: str, need: str) -> tuple[Insight, Match]:
    insight = db.get(Insight, insight_id)
    if insight is None:
        raise HTTPException(404, "Not found")
    return insight, match_for(db, user, insight.match_id, need)


@router.patch("/insights/{insight_id}")
def update_insight(insight_id: str, body: schemas.InsightUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Add the coach's note, or reject an insight so it no longer appears in reports."""
    insight, match = _insight(db, user, insight_id, "edit")
    if "coach_note" in body.model_fields_set:
        insight.coach_note = body.coach_note or None
    if body.status is not None:
        insight.status = body.status
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="insight.updated", object_type="insight", object_id=insight.id,
          match_id=match.id, detail={"fields": sorted(body.model_fields_set)})
    db.commit()
    return serializers.insight(insight)


@router.post("/insights/{insight_id}/feedback")
def insight_feedback(insight_id: str, body: schemas.Feedback, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Useful / not useful. Stored in its own table; it never changes events, metrics or models."""
    insight, match = _insight(db, user, insight_id, "read")
    row = db.execute(select(InsightFeedback).where(InsightFeedback.insight_id == insight.id, InsightFeedback.user_id == user.id)).scalar_one_or_none()
    if row is None:
        row = InsightFeedback(insight_id=insight.id, insight_key=insight.key, match_id=match.id, user_id=user.id, rating=body.rating,
                              comment=body.comment)
        db.add(row)
    else:
        row.rating, row.comment, row.created_at = body.rating, body.comment, utcnow()
    db.commit()
    return {"rating": row.rating, "comment": row.comment}


@router.delete("/insights/{insight_id}/feedback", status_code=204)
def clear_feedback(insight_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> None:
    insight, _ = _insight(db, user, insight_id, "read")
    row = db.execute(select(InsightFeedback).where(InsightFeedback.insight_id == insight.id, InsightFeedback.user_id == user.id)).scalar_one_or_none()
    if row is not None:
        db.delete(row)
        db.commit()


# ---------- report and exports ----------

def _lineage(db: Session, match: Match, snapshot_version: str) -> dict:
    run = db.execute(select(ProcessingRun).where(ProcessingRun.match_id == match.id, ProcessingRun.status.in_(("completed", "partial")))
                     .order_by(ProcessingRun.created_at.desc())).scalars().first() or latest_run(db, match.id)
    asset = source_asset(db, match.id)
    return {"pipeline_version": run.pipeline_version if run else PIPELINE_VERSION, "model_versions": (run.model_versions if run else {}) or {},
            "metric_version": snapshot_version, "schema_version": SCHEMA_VERSION, "config_hash": run.config_hash if run else None,
            "run_id": run.id if run else None, "input_sha256": asset.sha256 if asset else None,
            "processed_at": iso(run.finished_at) if run else None}


@router.get("/matches/{match_id}/report")
def match_report(match_id: str, record: bool = Query(False, description="write an 'exported' audit entry"),
                 user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Everything the printable report shows, with the versions that produced it."""
    match = match_for(db, user, match_id)
    metrics = _metrics_payload(db, match)
    used = {"rally_count", "rally_duration", "rally_margin", "shot_distribution", "unknown_share", "contact_zone"}
    used |= {row["id"] for row in metrics["values"]["head_to_head"]}
    insights = [i for i in _insights(db, match, user) if i["status"] == "active"]
    used |= {i["metric_id"] for i in insights}
    rallies = _rally_list(db, match)
    workspace = db.get(Workspace, match.workspace_id)
    if record:
        audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="report.exported", object_type="match", object_id=match.id,
              match_id=match.id, detail={"format": "report", "metric_version": metrics["metric_version"]})
        db.commit()
    return {
        "generated_at": iso(utcnow()), "generated_by": user.name, "workspace": workspace.name,
        "match": serializers.match_summary(match), "lineage": _lineage(db, match, metrics["metric_version"]),
        "metrics": metrics, "insights": insights,
        "rallies": [{k: r[k] for k in ("id", "number", "start_ms", "end_ms", "duration_ms", "game", "winner", "winner_guessed", "ended_by", "tags",
                                        "bookmarked", "provenance", "needs_review")} | {"shots": len(r["events"])} for r in rallies],
        "glossary": [m for m in glossary.load_glossary()["metrics"] if m["id"] in used and m["id"] not in metrics["suppressed"]],
        "notice": "Analysis assistant, not a referee. Values are estimates from video; see caveats and sample sizes.",
    }


def _csv(rows: list[dict], columns: list[str], filename: str) -> Response:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return Response(buffer.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/matches/{match_id}/export/{kind}.csv")
def export_csv(match_id: str, kind: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> Response:
    if kind not in {"events", "rallies"}:
        raise HTTPException(404, "Not found")
    match = match_for(db, user, match_id)
    snapshot = analytics.current_snapshot(db, match)
    lineage = _lineage(db, match, snapshot.metric_version)
    names = {p.id: p.name for p in match.players}
    teams = {p.id: p.team for p in match.players}
    rallies = _rally_list(db, match)
    stamp = {"match_id": match.id, "pipeline_version": lineage["pipeline_version"], "metric_version": lineage["metric_version"],
             "schema_version": lineage["schema_version"]}
    if kind == "rallies":
        rows = [{**stamp, "rally": r["number"], "rally_id": r["id"], "start_ms": r["start_ms"], "end_ms": r["end_ms"],
                 "duration_ms": r["duration_ms"], "game": r["game"], "winner": "unknown" if r["winner_guessed"] else r["winner"] or "unknown",
                 "winner_guess": r["winner"] if r["winner_guessed"] else "", "ended_by": r["ended_by"],
                 "shots": len(r["events"]), "tags": "; ".join(r["tags"]), "confidence": r["confidence"], "provenance": r["provenance"],
                 "annotation_status": r["annotation_status"]} for r in rallies]
        columns = ["match_id", "rally", "rally_id", "start_ms", "end_ms", "duration_ms", "game", "winner", "winner_guess", "ended_by", "shots", "tags",
                   "confidence", "provenance", "annotation_status", "pipeline_version", "metric_version", "schema_version"]
    else:
        rows = []
        for r in rallies:
            for index, e in enumerate(r["events"], start=1):
                xy = e["court_xy_m"] or [None, None]
                rows.append({**stamp, "rally": r["number"], "shot_index": index, "event_id": e["id"], "timestamp_ms": e["timestamp_ms"],
                             "shot_class": e["shot_class"], "hitter": names.get(e["hitter_id"] or "", ""), "team": teams.get(e["hitter_id"] or "", ""),
                             "court_x_m": xy[0], "court_y_m": xy[1], "confidence": e["confidence"], "provenance": e["provenance"],
                             "model_version": e["model_version"] or "", "annotation_status": e["annotation_status"],
                             "original_class": (e["original"] or {}).get("shot_class", "")})
        columns = ["match_id", "rally", "shot_index", "event_id", "timestamp_ms", "shot_class", "hitter", "team", "court_x_m", "court_y_m",
                   "confidence", "provenance", "model_version", "annotation_status", "original_class", "pipeline_version",
                   "metric_version", "schema_version"]
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="report.exported", object_type="match", object_id=match.id,
          match_id=match.id, detail={"format": f"{kind}.csv", "rows": len(rows)})
    db.commit()
    return _csv(rows, columns, f"{kind}-{match.date or 'match'}-{match.id[:8]}.csv")


@router.get("/matches/{match_id}/labels")
def export_labels(match_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Verified rallies and shots in the `labels.jsonl` format the training code reads (one SequenceItem).

    Only for workspaces that opted in to training use, and only items a person looked at: not those accepted in bulk.
    This is the governed path from corrections to a dataset version; it does not retrain anything.
    """
    match = match_for(db, user, match_id, "admin")
    workspace = db.get(Workspace, match.workspace_id)
    if not workspace.training_opt_in:
        raise HTTPException(403, "This workspace has not opted in to training use of its footage. An owner can enable it in workspace settings.")
    labels = training_data.labels_of(db, match)
    audit(db, workspace_id=match.workspace_id, actor_id=user.id, action="labels.exported", object_type="match", object_id=match.id,
          match_id=match.id, detail={"rallies": len(labels["rallies"]), "events": len(labels["events"])})
    db.commit()
    return labels


# ---------- multi-match profiles (FR-14) ----------

def _snapshots(db: Session, match_ids: list[str]) -> dict[str, MetricSnapshot]:
    rows = db.execute(select(MetricSnapshot).where(MetricSnapshot.match_id.in_(match_ids), MetricSnapshot.is_current.is_(True))).scalars()
    return {s.match_id: s for s in rows}


def _whole(match: Match) -> str:
    """The match a part belongs to: parts of one match share it."""
    return match.group_id or match.id


def _flags(snapshot: MetricSnapshot | None, rallies: int) -> list[str]:
    if snapshot is None:
        return ["not analysed yet"]
    flags = []
    values = snapshot.values
    if snapshot.metric_version != glossary.metric_version():
        flags.append(f"computed with {snapshot.metric_version}; current definitions are {glossary.metric_version()}")
    if rallies < MIN_PROFILE_RALLIES:
        flags.append(f"only {rallies} rallies recorded")
    if values["quality"].get("camera_moved"):
        flags.append("the camera moved: position metrics unavailable")
    elif values["quality"]["calibration"] in ("none", "poor"):
        flags.append("no usable court calibration: position metrics unavailable")
    return flags


@router.get("/players/{player_id}/profile")
def player_profile(player_id: str, kind: Literal["singles", "doubles"] | None = None, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    player = db.get(Player, player_id)
    if player is None:
        raise HTTPException(404, "Not found")
    membership(db, user, player.workspace_id)
    slots = db.execute(select(MatchPlayer, Match).join(Match, Match.id == MatchPlayer.match_id)
                       .where(MatchPlayer.player_id == player.id, Match.status != "deleted")
                       .order_by(Match.date.desc().nulls_last(), Match.created_at.desc())).all()
    snapshots = _snapshots(db, [m.id for _, m in slots])
    # Singles and doubles are different games: their numbers are never added together.
    kinds = Counter("singles" if m.format == "singles" else "doubles" for _, m in slots)
    kind = kind or ("singles" if kinds["singles"] > kinds["doubles"] else "doubles")
    slots = [(s, m) for s, m in slots if (m.format == "singles") == (kind == "singles")]
    # The parts of one match count together: a short part is not left out when the match as a whole is long enough.
    together: Counter = Counter()
    for _, m in slots:
        if m.id in snapshots and snapshots[m.id].metric_version == glossary.metric_version():
            together[_whole(m)] += snapshots[m.id].values["sample"]["rallies"]
    shot_counts: Counter = Counter()
    zone_counts: Counter = Counter()
    rallies_won = rallies_decided = shots = 0
    matches = []
    trend = []
    for slot, match in slots:
        snapshot = snapshots.get(match.id)
        flags = _flags(snapshot, together[_whole(match)])
        row = {"match": serializers.match_summary(match), "team": slot.team, "flags": flags, "included": False}
        version_ok = snapshot is not None and snapshot.metric_version == glossary.metric_version()
        if version_ok and together[_whole(match)] >= MIN_PROFILE_RALLIES:
            values = snapshot.values
            mine = next((p for p in values["players"] if p["id"] == slot.id), None)
            team = values["teams"][slot.team]["rallies_won"]
            row.update({"included": True, "rallies_won": team["value"], "rallies_decided": team["n"], "shots": mine["shots"] if mine else 0})
            rallies_won += team["value"]
            rallies_decided += team["n"]
            if team["n"]:
                trend.append({"date": match.date, "match_id": match.id, "win_rate": pct(team["value"], team["n"])})
            if mine:
                shots += mine["shots"]
                shot_counts.update(mine["shot_counts"])
                zone_counts.update(mine["zone_counts"])
        matches.append(row)
    included = len({(m["match"]["group"] or m["match"])["id"] for m in matches if m["included"]})
    located = sum(zone_counts.values())
    return {
        "player": {**serializers.player(player), "initials": serializers.initials(player.name)},
        "kind": kind, "kinds": {"singles": kinds["singles"], "doubles": kinds["doubles"]},
        "matches": matches, "included_matches": included, "insufficient": included == 0,
        "totals": {"rallies_won": rallies_won, "rallies_decided": rallies_decided, "rally_win_rate": pct(rallies_won, rallies_decided),
                   "shots": shots, "shots_located": located},
        "shot_mix": [{"cls": c, "count": shot_counts[c], "share": pct(shot_counts[c], shots)} for c in SHOT_CLASSES if shot_counts[c]],
        "zones": {z: pct(zone_counts[z], located) or 0.0 for z in ZONES} if located else None,
        "trend": list(reversed(trend)),
        "metric_version": glossary.metric_version(),
        "note": "Only matches computed with the current metric definitions and at least "
                f"{MIN_PROFILE_RALLIES} recorded rallies are combined. Others are listed with the reason.",
    }


# ---------- opponent scouting (FR-15) ----------

@router.get("/workspaces/{workspace_id}/opponents")
def opponents(workspace_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    """Opposing teams met so far, with tendencies once there are enough matches. Every tendency carries its counts."""
    membership(db, user, workspace_id)
    matches = list(db.execute(select(Match).where(Match.workspace_id == workspace_id, Match.status != "deleted")
                              .order_by(Match.date.desc().nulls_last())).scalars())
    snapshots = _snapshots(db, [m.id for m in matches])
    groups: dict[tuple, list[Match]] = defaultdict(list)
    for m in matches:
        them = sorted((p.player_id or p.name.lower(), p.name) for p in m.players if p.team == "them")
        if them and not (m.group_id and any(p.player_id is None for p in m.players if p.team == "them")):   # not named yet
            groups[tuple(k for k, _ in them)].append(m)
    out = []
    for key, group in groups.items():
        names = sorted(p.name for p in group[0].players if p.team == "them")
        fresh = [m for m in group if m.id in snapshots and snapshots[m.id].metric_version == glossary.metric_version()]
        together: Counter = Counter()
        for m in fresh:
            together[_whole(m)] += snapshots[m.id].values["sample"]["rallies"]
        usable = [m for m in fresh if together[_whole(m)] >= MIN_PROFILE_RALLIES]
        met = len({_whole(m) for m in usable})
        wins = sum(1 for m in group if m.score and sum(g["us"] > g["them"] for g in m.score) > sum(g["them"] > g["us"] for g in m.score))
        losses = sum(1 for m in group if m.score and sum(g["them"] > g["us"] for g in m.score) > sum(g["us"] > g["them"] for g in m.score))
        rallies = sum(snapshots[m.id].values["sample"]["rallies"] for m in group if m.id in snapshots)
        tendencies = []
        if met >= MIN_SCOUTING_MATCHES:
            def combine(pick) -> tuple[int, int, list[float]]:
                sums: dict[str, list[int]] = defaultdict(lambda: [0, 0])
                for m in usable:
                    a, b = pick(snapshots[m.id].values)
                    sums[_whole(m)][0] += a
                    sums[_whole(m)][1] += b
                return sum(a for a, _ in sums.values()), sum(b for _, b in sums.values()), [100.0 * a / b for a, b in sums.values() if b]

            def add(metric_id: str, label: str, pick, min_n: int) -> None:
                s, n, per = combine(pick)
                if n >= min_n and len(per) >= MIN_SCOUTING_MATCHES:
                    tendencies.append({"metric_id": metric_id, "label": label, "value": pct(s, n), "count": s, "n": n,
                                       "range": [round(min(per), 1), round(max(per), 1)], "matches": len(per),
                                       "match_ids": [m.id for m in usable]})

            add("third_shot_drop_share", "Third shot is a drop",
                lambda v: (v["teams"]["them"]["third_shot_drop_share"]["successes"], v["teams"]["them"]["third_shot_drop_share"]["n"]), 10)
            add("kitchen_established", "At the kitchen line within five shots" if len(names) == 1 else "Both players at the kitchen line within five shots",
                lambda v: (v["teams"]["them"]["kitchen_established"]["successes"], v["teams"]["them"]["kitchen_established"]["n"]), 10)
            add("serve_win_rate", "Rallies won when serving",
                lambda v: (v["teams"]["them"]["serve_win_rate"]["successes"], v["teams"]["them"]["serve_win_rate"]["n"]), 10)
            for cls in ("dink", "drive", "lob"):
                add("shot_distribution", f"Share of shots that are {cls}s",
                    lambda v, c=cls: (next((r["count"] for r in v["shot_distribution"]["them"]["rows"] if r["cls"] == c), 0),
                                      v["shot_distribution"]["them"]["total"]), 40)
            add("contact_zone", "Contacts made from the kitchen zones",
                lambda v: (v["contact_zones"]["them"]["all"]["counts"]["kitchenL"] + v["contact_zones"]["them"]["all"]["counts"]["kitchenR"],
                           v["contact_zones"]["them"]["all"]["n_contacts"]), 40)
        out.append({
            "key": "|".join(key), "names": names, "title": " / ".join(n.split()[-1] for n in names),
            "initials": "".join(n.split()[-1][0] for n in names).upper(),
            "matches": len({_whole(m) for m in group}), "usable_matches": met, "record": {"won": wins, "lost": losses}, "rallies": rallies,
            "insufficient": met < MIN_SCOUTING_MATCHES, "min_matches": MIN_SCOUTING_MATCHES,
            "tendencies": tendencies, "match_ids": [m.id for m in group],
            "caveat": "Observed frequencies across the listed matches, not predictions. Ranges show how much they varied match to match.",
        })
    out.sort(key=lambda o: (-o["matches"], o["title"]))
    return out
