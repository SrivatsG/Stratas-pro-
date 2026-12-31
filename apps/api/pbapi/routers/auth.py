from __future__ import annotations

import logging
import secrets
from datetime import timedelta
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import schemas, serializers
from ..config import Settings
from ..db import utcnow
from ..deps import SESSION_COOKIE, audit, current_user, get_db, get_settings
from ..google import GoogleClient, GoogleError, GoogleIdentity
from ..models import AuthSession, Membership, User, Workspace
from ..ratelimit import AuthLimits
from ..security import hash_password, new_token, seal, unseal, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])
log = logging.getLogger("pbapi.auth")

# A fixed hash to compare against when the email is unknown, so both cases take the same time.
_DUMMY_HASH = hash_password("not-a-real-password")

GOOGLE_PATH = "/api/v1/auth/google"
STATE_COOKIE = "pbiq_google"        # who asked: state, nonce, PKCE verifier and where to go afterwards
LINK_COOKIE = "pbiq_google_link"    # a proven Google account waiting for its owner to confirm the password
GOOGLE_TTL_S = 600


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


def _create_account(db: Session, *, email: str, name: str, password: str, workspace_name: str | None = None,
                    google_sub: str | None = None) -> User:
    """A new user and the workspace they own."""
    user = User(email=email, name=name, password_hash=hash_password(password), google_sub=google_sub)
    db.add(user)
    db.flush()
    workspace = Workspace(name=(workspace_name or f"{name}'s workspace")[:200], owner_id=user.id)
    db.add(workspace)
    db.flush()
    db.add(Membership(workspace_id=workspace.id, user_id=user.id, role="owner"))
    audit(db, workspace_id=workspace.id, actor_id=user.id, action="workspace.created", object_type="workspace", object_id=workspace.id)
    return user


@router.get("/options")
def options(request: Request, settings: Settings = Depends(get_settings)) -> dict:
    """What the sign-in page may offer."""
    return {"google": request.app.state.google.enabled, "signup": settings.allow_signup}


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
    user = _create_account(db, email=body.email, name=body.name, password=body.password, workspace_name=body.workspace_name)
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
    if request.cookies.get(LINK_COOKIE):
        _link_google(db, user, unseal(settings.secret_key, "google-link", request.cookies[LINK_COOKIE]))
        response.delete_cookie(LINK_COOKIE, path="/api/v1/auth", httponly=True, secure=settings.secure_cookies, samesite="strict")
    token = _issue(db, user, settings, response)
    db.commit()
    return {"token": token, "user": serializers.user(user), "workspaces": _workspaces(db, user)}


# ---------- Google ----------

def _link_google(db: Session, user: User, waiting: dict | None) -> None:
    """Connect the Google account this browser proved a moment ago, now that the password proved the rest."""
    if not waiting or user.google_sub or waiting.get("email") != user.email:
        return
    if db.execute(select(User.id).where(User.google_sub == waiting["sub"])).first():
        return
    user.google_sub = waiting["sub"]
    audit(db, workspace_id=None, actor_id=user.id, action="user.google_linked", object_type="user", object_id=user.id)


def _safe_next(path: str | None) -> str:
    """Only ever return to a dashboard page of our own."""
    ok = path and len(path) <= 500 and "\\" not in path and path.isprintable() and (path == "/dashboard" or path.startswith(("/dashboard/", "/dashboard?")))
    return path if ok else "/dashboard"


def _back_to_login(settings: Settings, reason: str, next_path: str) -> RedirectResponse:
    """The sign-in page turns `reason` into a sentence (GOOGLE_MESSAGES in apps/web/app/login/page.tsx)."""
    response = RedirectResponse(f"{settings.web_url}/login?" + urlencode({"google": reason, "next": next_path}), status_code=303)
    response.delete_cookie(STATE_COOKIE, path=GOOGLE_PATH, httponly=True, secure=settings.secure_cookies, samesite="lax")
    return response


@router.get("/google/start")
def google_start(request: Request, next: str | None = None, settings: Settings = Depends(get_settings)) -> Response:
    google: GoogleClient = request.app.state.google
    after = _safe_next(next)
    if not google.enabled:
        return _back_to_login(settings, "off", after)
    ask = {"state": secrets.token_urlsafe(32), "nonce": secrets.token_urlsafe(32), "verifier": secrets.token_urlsafe(64), "next": after}
    response = RedirectResponse(google.authorize_url(ask["state"], ask["nonce"], ask["verifier"]), status_code=303)
    # Lax, not Strict: the browser comes back here from Google's site and has to bring this cookie.
    response.set_cookie(STATE_COOKIE, seal(settings.secret_key, "google-state", ask, GOOGLE_TTL_S), max_age=GOOGLE_TTL_S, path=GOOGLE_PATH,
                        httponly=True, secure=settings.secure_cookies, samesite="lax")
    return response


@router.get("/google/callback")
def google_callback(request: Request, state: str = "", code: str = "", error: str = "", db: Session = Depends(get_db),
                    settings: Settings = Depends(get_settings)) -> Response:
    google: GoogleClient = request.app.state.google
    ask = unseal(settings.secret_key, "google-state", request.cookies.get(STATE_COOKIE))
    after = _safe_next(ask["next"] if ask else None)
    if not google.enabled:
        return _back_to_login(settings, "off", after)
    if ask is None or not secrets.compare_digest(ask["state"].encode(), state.encode()):
        return _back_to_login(settings, "expired", after)
    if error or not code:
        return _back_to_login(settings, "cancelled" if error == "access_denied" else "failed", after)
    limits, address = _limits(request), _address(request)
    if limits.address.retry_after(address):
        return _back_to_login(settings, "busy", after)
    try:
        who = google.identity(google.exchange(code, ask["verifier"]), ask["nonce"])
    except GoogleError as exc:
        limits.address.hit(address)
        log.warning("Google sign-in failed: %s", exc)
        return _back_to_login(settings, "failed", after)

    user = db.execute(select(User).where(User.google_sub == who.sub)).scalar_one_or_none()
    if user is None:
        known = db.execute(select(User).where(User.email == who.email)).scalar_one_or_none()
        if known is not None:
            return _confirm_with_password(settings, known, who, after)
        if not settings.allow_signup:
            return _back_to_login(settings, "closed", after)
        if limits.signup.retry_after(address):
            return _back_to_login(settings, "busy", after)
        limits.signup.hit(address)
        try:
            user = _create_account(db, email=who.email, name=who.name, password=secrets.token_urlsafe(48), google_sub=who.sub)
        except IntegrityError:      # the same person signed up in another tab a moment ago
            db.rollback()
            return _back_to_login(settings, "failed", after)
    if not user.is_active:
        return _back_to_login(settings, "inactive", after)
    response = RedirectResponse(settings.web_url + after, status_code=303)
    _issue(db, user, settings, response)
    db.commit()
    response.delete_cookie(STATE_COOKIE, path=GOOGLE_PATH, httponly=True, secure=settings.secure_cookies, samesite="lax")
    return response


def _confirm_with_password(settings: Settings, known: User, who: GoogleIdentity, after: str) -> Response:
    """The email already has an account. Sign-up never checked that whoever made it owns the address, so
    joining the two by email alone could hand a visitor an account someone else still has the password to.
    One password sign-in connects them (`_link_google`)."""
    if known.google_sub:            # connected to a different Google account
        return _back_to_login(settings, "other", after)
    response = _back_to_login(settings, "password", after)
    response.set_cookie(LINK_COOKIE, seal(settings.secret_key, "google-link", {"sub": who.sub, "email": who.email}, GOOGLE_TTL_S),
                        max_age=GOOGLE_TTL_S, path="/api/v1/auth", httponly=True, secure=settings.secure_cookies, samesite="strict")
    return response


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, user: User = Depends(current_user), db: Session = Depends(get_db),
           settings: Settings = Depends(get_settings)) -> None:
    db.execute(delete(AuthSession).where(AuthSession.id == request.state.auth_session_id))
    db.commit()
    response.delete_cookie(SESSION_COOKIE, path="/api/v1", httponly=True, secure=settings.secure_cookies, samesite="strict")


@router.get("/me")
def me(user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    return {"user": serializers.user(user), "workspaces": _workspaces(db, user)}
