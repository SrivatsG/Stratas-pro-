from __future__ import annotations

import logging
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .. import schemas, serializers
from ..config import Settings
from ..db import utcnow
from ..deps import SESSION_COOKIE, audit, current_user, get_db, get_settings
from ..models import AuthSession, Membership, User, Workspace
from ..ratelimit import AuthLimits
from ..security import hash_password, new_token, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])
log = logging.getLogger("pbapi.auth")

# A fixed hash to compare against when the email is unknown, so both cases take the same time.
_DUMMY_HASH = hash_password("not-a-real-password")


def _limits(request: Request) -> AuthLimits:
    return request.app.state.auth_limits


def _address(request: Request) -> str:
    """The client address. Behind a proxy this is only right when uvicorn trusts the proxy
    (FORWARDED_ALLOW_IPS); otherwise every client shares the proxy's address."""
    return request.client.host if request.client else "unknown"


def _too_many(seconds: int, what: str) -> HTTPException:
    minutes = max(1, round(seconds / 60))
    return HTTPException(429, f"Too many {what}. Try again in {minutes} minute{'s' if minutes != 1 else ''}.",
                         headers={"Retry-After": str(seconds)})


def _issue(db: Session, user: User, settings: Settings, response: Response) -> str:
    """Create a session and set it as an HttpOnly cookie. The token is also returned for
    non-browser clients (scripts, tests), which send it as a Bearer header."""
    db.execute(delete(AuthSession).where(AuthSession.expires_at < utcnow()))
    token, digest = new_token()
    db.add(AuthSession(user_id=user.id, token_hash=digest, expires_at=utcnow() + timedelta(hours=settings.token_ttl_hours)))
    response.set_cookie(SESSION_COOKIE, token, max_age=settings.token_ttl_hours * 3600, path="/api/v1",
                        httponly=True, secure=settings.secure_cookies, samesite="strict")
    return token


def _workspaces(db: Session, user: User) -> list[dict]:
    rows = db.execute(select(Workspace, Membership.role).join(Membership, Membership.workspace_id == Workspace.id)
                      .where(Membership.user_id == user.id).order_by(Workspace.created_at)).all()
    return [serializers.workspace(w, role) for w, role in rows]


@router.post("/register", status_code=201)
def register(body: schemas.Register, request: Request, response: Response, db: Session = Depends(get_db),
             settings: Settings = Depends(get_settings)) -> dict:
    if not settings.allow_signup:
        raise HTTPException(403, "Sign-up is closed. Ask a workspace owner to add you.")
    limits, address = _limits(request), _address(request)
    wait = limits.signup.retry_after(address)
    if wait:
        raise _too_many(wait, "new accounts from this network")
    limits.signup.hit(address)   # every attempt counts, so sign-up cannot be used to test which emails exist
    if db.execute(select(User.id).where(User.email == body.email)).first():
        raise HTTPException(409, "An account with this email already exists")
    user = User(email=body.email, name=body.name, password_hash=hash_password(body.password))
    db.add(user)
    db.flush()
    workspace = Workspace(name=body.workspace_name or f"{body.name}'s workspace", owner_id=user.id)
    db.add(workspace)
    db.flush()
    db.add(Membership(workspace_id=workspace.id, user_id=user.id, role="owner"))
    audit(db, workspace_id=workspace.id, actor_id=user.id, action="workspace.created", object_type="workspace", object_id=workspace.id)
    token = _issue(db, user, settings, response)
    db.commit()
    return {"token": token, "user": serializers.user(user), "workspaces": _workspaces(db, user)}


@router.post("/login")
def login(body: schemas.Login, request: Request, response: Response, db: Session = Depends(get_db),
          settings: Settings = Depends(get_settings)) -> dict:
    limits, address = _limits(request), _address(request)
    wait = max(limits.account.retry_after(body.email), limits.address.retry_after(address))
    if wait:
        raise _too_many(wait, "sign-in attempts")
    user = db.execute(select(User).where(User.email == body.email)).scalar_one_or_none()
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok or not user.is_active:
        limits.account.hit(body.email)
        limits.address.hit(address)
        if limits.account.retry_after(body.email):
            log.warning("sign-in paused for an account after %d failed attempts (from %s)", settings.login_account_failures, address)
        raise HTTPException(401, "Email or password is incorrect")
    limits.account.reset(body.email)
    token = _issue(db, user, settings, response)
    db.commit()
    return {"token": token, "user": serializers.user(user), "workspaces": _workspaces(db, user)}


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, user: User = Depends(current_user), db: Session = Depends(get_db),
           settings: Settings = Depends(get_settings)) -> None:
    db.execute(delete(AuthSession).where(AuthSession.id == request.state.auth_session_id))
    db.commit()
    response.delete_cookie(SESSION_COOKIE, path="/api/v1", httponly=True, secure=settings.secure_cookies, samesite="strict")


@router.get("/me")
def me(user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    return {"user": serializers.user(user), "workspaces": _workspaces(db, user)}
