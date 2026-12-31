"""One match filmed in several parts: the parts in order, and every player's numbers added up over them."""

from __future__ import annotations

from collections import Counter

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import schemas, serializers
from ..analytics import glossary, service as analytics
from ..analytics.engine import SHOT_CLASSES, ZONES, pct
from ..db import iso
from ..deps import audit, current_user, get_db, membership
from ..models import Match, MatchGroup, MetricSnapshot, User
from .matches import _counts, _resolve_player, _run_json, latest_run, source_asset

router = APIRouter(tags=["match groups"])


def _group(db: Session, user: User, group_id: str, need: str = "read") -> MatchGroup:
    group = db.get(MatchGroup, group_id)
    if group is None:
        raise HTTPException(404, "Not found")
    membership(db, user, group.workspace_id, need)
    return group


def parts_of(db: Session, group: MatchGroup) -> list[Match]:
    return list(db.execute(select(Match).where(Match.group_id == group.id, Match.status != "deleted")
                           .order_by(Match.group_position, Match.created_at)).scalars())


def _set_parts(db: Session, group: MatchGroup, match_ids: list[str]) -> None:
    if len(set(match_ids)) != len(match_ids):
        raise HTTPException(422, "A part is listed twice")
    chosen = {m.id: m for m in db.execute(select(Match).where(Match.id.in_(match_ids), Match.status != "deleted",
                                                              Match.workspace_id == group.workspace_id)).scalars()}
    if len(chosen) != len(match_ids):
        raise HTTPException(422, "One of these matches is not in this workspace")
    taken = next((m for m in chosen.values() if m.group_id not in (None, group.id)), None)
    if taken is not None:
        raise HTTPException(409, f"'{taken.event or 'Untitled match'}' is already part of another match")
    for m in parts_of(db, group):
        if m.id not in chosen:
            m.group_id = m.group_position = None
    for position, match_id in enumerate(match_ids, start=1):
        chosen[match_id].group_id, chosen[match_id].group_position = group.id, position
    db.flush()


def _players(parts: list[Match], snapshots: dict[str, MetricSnapshot]) -> list[dict]:
    """One row per person. Someone not on the roster yet is told apart by the name they carry in the parts."""
    rows: dict[str, dict] = {}
    for m in parts:
        values = snapshots[m.id].values if m.id in snapshots else None
        for p in m.players:
            if p.player_id is None and p not in m.players_in_view:
                continue            # beyond the camera's view, and nobody has said who it was
            row = rows.setdefault(p.player_id or f"name:{p.name}", {
                "player_id": p.player_id, "name": p.name, "initials": serializers.initials(p.name), "parts": [], "rallies": 0,
                "won": 0, "decided": 0, "shots": 0, "mix": Counter(), "zones": Counter()})
            row["parts"].append(m.group_position)
            if values is None:
                continue
            won = values["teams"][p.team]["rallies_won"]
            mine = next((x for x in values["players"] if x["id"] == p.id), None)
            row["rallies"] += values["sample"]["rallies"]
            row["won"] += won["value"]
            row["decided"] += won["n"]
            if mine:
                row["shots"] += mine["shots"]
                row["mix"].update(mine["shot_counts"])
                row["zones"].update(mine["zone_counts"])
    out = []
    for row in rows.values():
        mix, zones = row.pop("mix"), row.pop("zones")
        located = sum(zones.values())
        out.append({**row, "win_rate": pct(row["won"], row["decided"]),
                    "shot_mix": [{"cls": c, "count": mix[c], "share": pct(mix[c], row["shots"])} for c in SHOT_CLASSES if mix[c]],
                    "shots_located": located, "zones": {z: pct(zones[z], located) or 0.0 for z in ZONES} if located else None})
    # people with a real name first, then whoever has the most rallies
    return sorted(out, key=lambda r: (r["player_id"] is None, -r["rallies"], r["parts"][0] or 0))


def _payload(db: Session, group: MatchGroup) -> dict:
    parts = parts_of(db, group)
    ids = [m.id for m in parts]
    counts = _counts(db, ids)
    # Numbers made with different definitions are never added together.
    current = {s.match_id: s for s in db.execute(select(MetricSnapshot).where(
        MetricSnapshot.match_id.in_(ids), MetricSnapshot.is_current.is_(True))).scalars() if s.metric_version == glossary.metric_version()}
    rows = []
    for m in parts:
        asset = source_asset(db, m.id)
        cal = analytics.active_calibration(db, m.id)
        length = None
        if asset is not None and asset.duration_ms:
            start, end = m.clip or (0, None)
            length = min(end or asset.duration_ms, asset.duration_ms) - start
        rows.append(serializers.match_summary(m, {
            "counts": counts[m.id], "run": _run_json(db, latest_run(db, m.id)), "duration_ms": length,
            "filename": asset.filename if asset else None, "calibration_quality": cal.quality if cal else None}))
    flows = [s.values["match_flow"] for s in current.values()]
    return {
        "id": group.id, "workspace_id": group.workspace_id, "name": group.name, "created_at": iso(group.created_at), "parts": rows,
        "totals": {"parts": len(parts), "ready": sum(m.status in ("completed", "partial") for m in parts),
                   "failed": sum(m.status == "failed" for m in parts), "duration_ms": sum(r["duration_ms"] or 0 for r in rows),
                   "rallies": sum(c["rallies"] for c in counts.values()), "shots": sum(c["shots"] for c in counts.values()),
                   "needs_review": sum(c["needs_review"] for c in counts.values()),
                   "without_winner": sum(f["unknown_winner"] for f in flows), "outdated": len(parts) - len(current)},
        "players": _players(parts, current),
        "note": "Each player's numbers add up only the parts they play in. Won and lost count rallies with a recorded winner.",
    }


@router.post("/workspaces/{workspace_id}/groups", status_code=201)
def create_group(workspace_id: str, body: schemas.GroupCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    membership(db, user, workspace_id, "edit")
    group = MatchGroup(workspace_id=workspace_id, name=body.name, created_by=user.id)
    db.add(group)
    db.flush()
    _set_parts(db, group, body.match_ids)
    audit(db, workspace_id=workspace_id, actor_id=user.id, action="group.created", object_type="match_group", object_id=group.id,
          detail={"name": group.name, "parts": len(body.match_ids)})
    db.commit()
    return _payload(db, group)


@router.get("/groups/{group_id}")
def get_group(group_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    return _payload(db, _group(db, user, group_id))


@router.patch("/groups/{group_id}")
def update_group(group_id: str, body: schemas.GroupUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    group = _group(db, user, group_id, "edit")
    if body.name is not None:
        group.name = body.name
    if body.match_ids is not None:
        _set_parts(db, group, body.match_ids)
    audit(db, workspace_id=group.workspace_id, actor_id=user.id, action="group.updated", object_type="match_group", object_id=group.id,
          detail={"fields": sorted(body.model_fields_set)})
    db.commit()
    return _payload(db, group)


@router.post("/groups/{group_id}/name-player")
def name_player(group_id: str, body: schemas.GroupNamePlayer, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Give someone their real name in every part they play in."""
    group = _group(db, user, group_id, "edit")
    slots = [(m, p) for m in parts_of(db, group) for p in m.players if p.name == body.current]
    if not slots:
        raise HTTPException(404, f"Nobody in this match is called '{body.current}'")
    # Our side in most of their parts = one of ours, if they are new to the roster.
    ours = sum(p.team == "us" for _, p in slots) * 2 >= len(slots)
    player = _resolve_player(db, group.workspace_id, schemas.TeamPlayer(name=body.name), "us" if ours else "them")
    for m, p in slots:
        clash = next((q for q in m.players if q.id != p.id and q.player_id == player.id), None)
        if clash is not None:
            db.rollback()
            raise HTTPException(409, f"{player.name} is already playing in part {m.group_position}, as someone else")
        p.player_id, p.name = player.id, player.name
        audit(db, workspace_id=group.workspace_id, actor_id=user.id, action="match.updated", object_type="match", object_id=m.id, match_id=m.id,
              detail={"changed": {f"team_{p.team}[{p.position}]": {"from": body.current, "to": player.name}}})
    db.flush()
    for m in {m.id: m for m, _ in slots}.values():
        analytics.recompute(db, m)       # the stored numbers carry the player's name
    db.commit()
    return _payload(db, group)


@router.delete("/groups/{group_id}")
def ungroup(group_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """Take the parts apart. Each one stays in the library as a match of its own; nothing is deleted."""
    group = _group(db, user, group_id, "edit")
    parts = parts_of(db, group)
    for m in db.execute(select(Match).where(Match.group_id == group.id)).scalars():
        m.group_id = m.group_position = None
    db.flush()
    audit(db, workspace_id=group.workspace_id, actor_id=user.id, action="group.removed", object_type="match_group", object_id=group.id,
          detail={"name": group.name, "parts": len(parts)})
    db.delete(group)
    db.commit()
    return {"removed": True, "parts": len(parts)}
