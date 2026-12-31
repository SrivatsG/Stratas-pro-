"""Request dependencies: database session, signed-in user and workspace access checks."""

from __future__ import annotations

from typing import Iterator
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import Settings
from .db import utcnow
from .models import ADMIN_ROLES, EDIT_ROLES, AuditLog, AuthSession, Event, Match, Membership, Rally, User
from .security import token_hash
from .storage import Storage


def get_db(request: Request) -> Iterator[Session]:
    session: Session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_storage(request: Request) -> Storage:
    return request.app.state.storage


SESSION_COOKIE = "pbiq_session"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _origin_of(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}".lower() if parts.scheme and parts.netloc else ""


def _check_origin(request: Request) -> None:
    """Cross-site request forgery guard for cookie sessions.

    Browsers attach the session cookie by themselves, so a request that changes something must
    come from one of the dashboard origins. The SameSite=Strict cookie already stops other sites;
    this also stops a sibling subdomain. Bearer-token clients are not affected: browsers never
    add that header on their own.
    """
    if request.method in SAFE_METHODS:
        return
    settings = request.app.state.settings
    allowed = {o.lower().rstrip("/") for o in settings.cors_origins} | {_origin_of(settings.public_url)}
    origin = request.headers.get("origin") or _origin_of(request.headers.get("referer", ""))
    if not origin or origin.lower().rstrip("/") not in allowed:
        raise HTTPException(403, "This request did not come from the dashboard")


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() == "bearer" and token:
        pass
    elif request.cookies.get(SESSION_COOKIE):
        token = request.cookies[SESSION_COOKIE]
        _check_origin(request)
    else:
        raise HTTPException(401, "Sign in to continue")
    row = db.execute(select(AuthSession).where(AuthSession.token_hash == token_hash(token.strip()))).scalar_one_or_none()
    if row is None or row.expires_at < utcnow():
        raise HTTPException(401, "Session expired — sign in again")
    user = db.get(User, row.user_id)
    if user is None or not user.is_active:
        raise HTTPException(401, "Account is not active")
    request.state.auth_session_id = row.id
    return user


def membership(db: Session, user: User, workspace_id: str, need: str = "read") -> Membership:
    """Return the caller's membership or fail. Non-members get 404, so workspace ids do not leak."""
    row = db.execute(select(Membership).where(Membership.workspace_id == workspace_id,
                                              Membership.user_id == user.id)).scalar_one_or_none()
    if row is None:
        raise HTTPException(404, "Not found")
    if need == "edit" and row.role not in EDIT_ROLES:
        raise HTTPException(403, "Your role can view this workspace but not change it")
    if need == "admin" and row.role not in ADMIN_ROLES:
        raise HTTPException(403, "Only the workspace owner can do this")
    return row


def match_for(db: Session, user: User, match_id: str, need: str = "read") -> Match:
    match = db.get(Match, match_id)
    if match is None or match.status == "deleted":
        raise HTTPException(404, "Not found")
    membership(db, user, match.workspace_id, need)
    return match


def attach_events(db: Session, match_id: str) -> None:
    """Point every shot at the rally that contains its timestamp (after rally boundaries changed or rallies were replaced)."""
    db.flush()
    rallies = list(db.execute(select(Rally).where(Rally.match_id == match_id, Rally.deleted.is_(False)).order_by(Rally.start_ms)).scalars())
    for e in db.execute(select(Event).where(Event.match_id == match_id, Event.deleted.is_(False))).scalars():
        owner = next((r.id for r in rallies if r.start_ms <= e.timestamp_ms <= r.end_ms), None)
        if e.rally_id != owner:
            e.rally_id = owner


def audit(db: Session, *, workspace_id: str | None, actor_id: str | None, action: str, object_type: str | None = None,
          object_id: str | None = None, detail: dict | None = None, match_id: str | None = None) -> None:
    """Add an audit row to the current transaction (committed with the change it describes)."""
    db.add(AuditLog(workspace_id=workspace_id, actor_id=actor_id, action=action, object_type=object_type,
                    object_id=object_id, detail=detail or {}, match_id=match_id))
