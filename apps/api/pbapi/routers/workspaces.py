from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import schemas, serializers
from ..deps import audit, current_user, get_db, membership
from ..models import AuditLog, Correction, Event, Match, MatchPlayer, Membership, Player, Rally, User, Workspace

router = APIRouter(tags=["workspaces"])


@router.post("/workspaces", status_code=201)
def create_workspace(body: schemas.WorkspaceCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    workspace = Workspace(name=body.name, owner_id=user.id)
    db.add(workspace)
    db.flush()
    db.add(Membership(workspace_id=workspace.id, user_id=user.id, role="owner"))
    audit(db, workspace_id=workspace.id, actor_id=user.id, action="workspace.created", object_type="workspace", object_id=workspace.id)
    db.commit()
    return serializers.workspace(workspace, "owner")


@router.get("/workspaces/{workspace_id}")
def get_workspace(workspace_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    m = membership(db, user, workspace_id)
    return serializers.workspace(db.get(Workspace, workspace_id), m.role)


@router.patch("/workspaces/{workspace_id}")
def update_workspace(workspace_id: str, body: schemas.WorkspaceUpdate, user: User = Depends(current_user),
                     db: Session = Depends(get_db)) -> dict:
    m = membership(db, user, workspace_id, "admin")
    workspace = db.get(Workspace, workspace_id)
    before = {"name": workspace.name, "retention_days": workspace.retention_days, "training_opt_in": workspace.training_opt_in}
    if body.name is not None:
        workspace.name = body.name
    if body.clear_retention:
        workspace.retention_days = None
    elif body.retention_days is not None:
        workspace.retention_days = body.retention_days
    if body.training_opt_in is not None:
        workspace.training_opt_in = body.training_opt_in
    after = {"name": workspace.name, "retention_days": workspace.retention_days, "training_opt_in": workspace.training_opt_in}
    changed = {k: {"from": before[k], "to": after[k]} for k in before if before[k] != after[k]}
    if changed:
        audit(db, workspace_id=workspace_id, actor_id=user.id, action="workspace.updated", object_type="workspace",
              object_id=workspace_id, detail={"changed": changed})
    db.commit()
    return serializers.workspace(workspace, m.role)


# ---------- members ----------

@router.get("/workspaces/{workspace_id}/members")
def list_members(workspace_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    membership(db, user, workspace_id)
    rows = db.execute(select(Membership).where(Membership.workspace_id == workspace_id).order_by(Membership.created_at)).scalars()
    return [serializers.member(m) for m in rows]


@router.post("/workspaces/{workspace_id}/members", status_code=201)
def add_member(workspace_id: str, body: schemas.MemberAdd, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    membership(db, user, workspace_id, "admin")
    if body.role == "owner":
        raise HTTPException(422, "A workspace has one owner")
    target = db.execute(select(User).where(User.email == body.email)).scalar_one_or_none()
    if target is None:
        raise HTTPException(404, "No account uses this email. Ask them to sign up first.")
    row = db.execute(select(Membership).where(Membership.workspace_id == workspace_id, Membership.user_id == target.id)).scalar_one_or_none()
    if row is not None and row.role == "owner":
        raise HTTPException(422, "The owner's role cannot be changed")
    if row is None:
        row = Membership(workspace_id=workspace_id, user_id=target.id, role=body.role)
        db.add(row)
    else:
        row.role = body.role
    audit(db, workspace_id=workspace_id, actor_id=user.id, action="member.set", object_type="user", object_id=target.id,
          detail={"role": body.role})
    db.commit()
    db.refresh(row)
    return serializers.member(row)


@router.delete("/workspaces/{workspace_id}/members/{user_id}", status_code=204)
def remove_member(workspace_id: str, user_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> None:
    membership(db, user, workspace_id, "admin")
    row = db.execute(select(Membership).where(Membership.workspace_id == workspace_id, Membership.user_id == user_id)).scalar_one_or_none()
    if row is None:
        raise HTTPException(404, "Not found")
    if row.role == "owner":
        raise HTTPException(422, "The owner cannot be removed")
    db.delete(row)
    audit(db, workspace_id=workspace_id, actor_id=user.id, action="member.removed", object_type="user", object_id=user_id)
    db.commit()


# ---------- roster ----------

@router.get("/workspaces/{workspace_id}/players")
def list_players(workspace_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    membership(db, user, workspace_id)
    counts = dict(db.execute(select(MatchPlayer.player_id, func.count(func.distinct(func.coalesce(Match.group_id, Match.id))))
                             .join(Match, Match.id == MatchPlayer.match_id)
                             .where(Match.workspace_id == workspace_id, Match.status != "deleted", MatchPlayer.player_id.is_not(None))
                             .group_by(MatchPlayer.player_id)).all())
    rows = db.execute(select(Player).where(Player.workspace_id == workspace_id).order_by(Player.is_own.desc(), Player.name)).scalars()
    return [{**serializers.player(p), "initials": serializers.initials(p.name), "matches": counts.get(p.id, 0)} for p in rows]


@router.post("/workspaces/{workspace_id}/players", status_code=201)
def create_player(workspace_id: str, body: schemas.PlayerCreate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    membership(db, user, workspace_id, "edit")
    player = Player(workspace_id=workspace_id, **body.model_dump())
    db.add(player)
    db.flush()
    audit(db, workspace_id=workspace_id, actor_id=user.id, action="player.created", object_type="player", object_id=player.id)
    db.commit()
    return serializers.player(player)


def _player(db: Session, user: User, player_id: str, need: str) -> Player:
    player = db.get(Player, player_id)
    if player is None:
        raise HTTPException(404, "Not found")
    membership(db, user, player.workspace_id, need)
    return player


@router.patch("/players/{player_id}")
def update_player(player_id: str, body: schemas.PlayerUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    player = _player(db, user, player_id, "edit")
    changes = body.model_dump(exclude_unset=True)
    if changes.get("name", player.name) is None or changes.get("is_own", player.is_own) is None:
        raise HTTPException(422, "name and is_own cannot be empty")
    for name, value in changes.items():
        setattr(player, name, value)
    if "name" in changes:   # keep the name shown on that player's matches in step
        for mp in db.execute(select(MatchPlayer).where(MatchPlayer.player_id == player.id)).scalars():
            mp.name = player.name
    audit(db, workspace_id=player.workspace_id, actor_id=user.id, action="player.updated", object_type="player", object_id=player.id,
          detail={"fields": sorted(changes)})
    db.commit()
    return serializers.player(player)


@router.delete("/players/{player_id}", status_code=204)
def delete_player(player_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)) -> None:
    player = _player(db, user, player_id, "edit")
    audit(db, workspace_id=player.workspace_id, actor_id=user.id, action="player.deleted", object_type="player", object_id=player.id)
    db.delete(player)   # match records keep the name; only the roster link is cleared
    db.commit()


# ---------- audit trail and review queue ----------

@router.get("/workspaces/{workspace_id}/audit")
def audit_trail(workspace_id: str, limit: int = Query(100, ge=1, le=500), before: str | None = None, match_id: str | None = None,
                user: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    membership(db, user, workspace_id)
    query = select(AuditLog, User.name).outerjoin(User, User.id == AuditLog.actor_id).where(AuditLog.workspace_id == workspace_id)
    if match_id:
        query = query.where(AuditLog.match_id == match_id)
    if before:
        cursor = db.get(AuditLog, before)
        if cursor is not None:
            query = query.where(AuditLog.created_at < cursor.created_at)
    rows = db.execute(query.order_by(AuditLog.created_at.desc(), AuditLog.id).limit(limit)).all()
    return [serializers.audit_row(a, name) for a, name in rows]


@router.get("/workspaces/{workspace_id}/review-queue")
def review_queue(workspace_id: str, limit: int = Query(50, ge=1, le=200), user: User = Depends(current_user),
                 db: Session = Depends(get_db)) -> dict:
    """Items a person should look at first: low-confidence or unknown model output, then pending corrections."""
    membership(db, user, workspace_id)
    live = select(Match.id).where(Match.workspace_id == workspace_id, Match.status != "deleted")
    events = db.execute(select(Event, Match.event, Match.date).join(Match, Match.id == Event.match_id)
                        .where(Event.match_id.in_(live), Event.deleted.is_(False), Event.annotation_status == "needs_review")
                        .order_by(Event.confidence, Event.timestamp_ms).limit(limit)).all()
    rallies = db.execute(select(Rally, Match.event, Match.date).join(Match, Match.id == Rally.match_id)
                         .where(Rally.match_id.in_(live), Rally.deleted.is_(False), Rally.annotation_status == "needs_review")
                         .order_by(Rally.confidence, Rally.start_ms).limit(limit)).all()
    pending = db.execute(select(func.count()).select_from(Correction)
                         .where(Correction.workspace_id == workspace_id, Correction.review_status == "pending")).scalar_one()
    items = [{"kind": "shot", "id": e.id, "match_id": e.match_id, "match": event, "date": date, "timestamp_ms": e.timestamp_ms,
              "confidence": e.confidence, "shot_class": e.shot_class,
              "why": "class unknown" if e.shot_class == "unknown" else "hitter unknown" if not (e.actor_player_id or e.actor_track_id)
              else "low confidence"} for e, event, date in events]
    items += [{"kind": "rally", "id": r.id, "match_id": r.match_id, "match": event, "date": date, "timestamp_ms": r.start_ms,
               "confidence": r.confidence, "why": "uncertain boundaries"} for r, event, date in rallies]
    items.sort(key=lambda i: i["confidence"])
    return {"items": items[:limit], "pending_corrections": pending}
