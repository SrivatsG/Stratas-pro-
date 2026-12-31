"""Google sign-in, with Google itself replaced by a stand-in."""

from __future__ import annotations

import base64
import json
import time
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from pbapi.config import _env_file, load_settings
from pbapi.google import GoogleClient, GoogleError, challenge
from pbapi.models import AuthSession, User, Workspace
from pbapi.security import seal, unseal

from conftest import PASSWORD, Session

WEB = "http://localhost:3100"
START, CALLBACK = "/api/v1/auth/google/start", "/api/v1/auth/google/callback"


def id_token(claims: dict) -> str:
    return "h." + base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=") + ".s"


class FakeGoogle(GoogleClient):
    """Answers the code exchange itself; `claims` overrides what the ID token says."""

    def __init__(self) -> None:
        super().__init__("client-1", "secret-1", "http://testserver" + CALLBACK)
        self.claims: dict = {}
        self.nonce = self.challenge = ""
        self.exchanged = 0

    def exchange(self, code: str, verifier: str) -> str:
        self.exchanged += 1
        if code != "good" or challenge(verifier) != self.challenge:
            raise GoogleError("code refused")
        return id_token({"iss": "https://accounts.google.com", "aud": "client-1", "exp": time.time() + 600, "nonce": self.nonce, "sub": "g-1",
                         "email": "New.Coach@example.test", "email_verified": True, "name": "New Coach"} | self.claims)


@pytest.fixture()
def google(app) -> FakeGoogle:
    app.state.google = FakeGoogle()
    return app.state.google


def begin(client: TestClient, google: FakeGoogle, next_path: str = "/dashboard/matches") -> str:
    """Press the button; returns the state Google would send back."""
    r = client.get(START, params={"next": next_path}, follow_redirects=False)
    assert r.status_code == 303
    asked = {k: v[0] for k, v in parse_qs(urlsplit(r.headers["location"]).query).items()}
    google.nonce, google.challenge = asked["nonce"], asked["code_challenge"]
    return asked["state"]


def finish(client: TestClient, state: str, **params) -> str:
    r = client.get(CALLBACK, params={"state": state, "code": "good"} | params, follow_redirects=False)
    assert r.status_code == 303, r.text
    return r.headers["location"]


def reason(location: str) -> str:
    assert location.startswith(WEB + "/login?"), location
    return parse_qs(urlsplit(location).query)["google"][0]


def count(app, model) -> int:
    with app.state.session_factory() as db:
        return db.execute(select(func.count()).select_from(model)).scalar_one()


def test_start_asks_google_for_identity_only(client, google):
    r = client.get(START, follow_redirects=False)
    url = urlsplit(r.headers["location"])
    asked = parse_qs(url.query)
    assert url.netloc == "accounts.google.com" and asked["scope"] == ["openid email profile"]
    assert asked["redirect_uri"] == ["http://testserver" + CALLBACK] and asked["code_challenge_method"] == ["S256"]
    assert "secret-1" not in r.headers["location"]
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "samesite=lax" in cookie.lower()


def test_new_person_gets_an_account_and_is_signed_in(client, app, google):
    assert finish(client, begin(client, google)) == WEB + "/dashboard/matches"
    me = client.get("/api/v1/auth/me").json()
    assert me["user"]["email"] == "new.coach@example.test" and me["user"]["name"] == "New Coach"
    assert [(w["name"], w["role"]) for w in me["workspaces"]] == [("New Coach's workspace", "owner")]
    # again, with the email changed at Google: the same account, found by Google's id
    google.claims = {"email": "renamed@example.test"}
    client.cookies.clear()
    finish(client, begin(client, google))
    assert client.get("/api/v1/auth/me").json()["user"]["id"] == me["user"]["id"]
    assert count(app, User) == count(app, Workspace) == 1


def test_google_account_has_no_usable_password(client, google):
    finish(client, begin(client, google))
    for guess in ("", "google", "None"):
        r = client.post("/api/v1/auth/login", json={"email": "new.coach@example.test", "password": guess})
        assert r.status_code == 401


def test_password_account_is_connected_only_after_the_password(client, app, google):
    existing = Session(client, "new.coach@example.test")
    client.cookies.clear()
    assert reason(finish(client, begin(client, google))) == "password"
    assert client.get("/api/v1/auth/me").status_code == 401            # nobody was signed in
    # someone who does not know the password does not get it connected
    bad = client.post("/api/v1/auth/login", json={"email": "new.coach@example.test", "password": "wrong-password-here"})
    assert bad.status_code == 401
    with app.state.session_factory() as db:
        assert db.get(User, existing.user["id"]).google_sub is None
    assert client.post("/api/v1/auth/login", json={"email": "new.coach@example.test", "password": PASSWORD}).status_code == 200
    client.cookies.clear()
    assert finish(client, begin(client, google)) == WEB + "/dashboard/matches"
    assert client.get("/api/v1/auth/me").json()["user"]["id"] == existing.user["id"]


def test_waiting_google_account_is_not_given_to_another_user(client, app, google):
    Session(client, "new.coach@example.test")
    other = Session(client, "other@example.test")
    client.cookies.clear()
    assert reason(finish(client, begin(client, google))) == "password"
    client.post("/api/v1/auth/login", json={"email": "other@example.test", "password": PASSWORD})
    with app.state.session_factory() as db:
        assert db.get(User, other.user["id"]).google_sub is None


def test_email_connected_to_a_different_google_account_is_refused(client, google):
    finish(client, begin(client, google))
    client.cookies.clear()
    google.claims = {"sub": "g-2"}
    assert reason(finish(client, begin(client, google))) == "other"
    assert client.get("/api/v1/auth/me").status_code == 401


def test_forged_missing_or_reused_state_is_refused(client, app, google):
    state = begin(client, google)
    assert reason(finish(client, "forged")) == "expired"
    assert reason(finish(client, state)) == "expired"                  # the refusal ended that sign-in
    state = begin(client, google)
    client.cookies.clear()                                             # a link opened in someone else's browser
    assert reason(finish(client, state)) == "expired"
    assert google.exchanged == 0 and count(app, User) == 0


@pytest.mark.parametrize("claims", [
    {"aud": "another-app"}, {"iss": "https://evil.example"}, {"exp": 1}, {"nonce": "other"}, {"email_verified": False},
    {"email_verified": None}, {"email": None}, {"sub": ""}])
def test_bad_id_tokens_are_refused(client, app, google, claims):
    google.claims = claims
    assert reason(finish(client, begin(client, google))) == "failed"
    assert count(app, User) == 0


def test_cancel_bad_code_and_limits(client, app, google):
    assert reason(finish(client, begin(client, google), code="", error="access_denied")) == "cancelled"
    assert reason(finish(client, begin(client, google), code="bad")) == "failed"
    app.state.auth_limits.signup.limit = 1
    finish(client, begin(client, google))
    google.claims = {"sub": "g-2", "email": "second@example.test"}
    assert reason(finish(client, begin(client, google))) == "busy"


def test_inactive_account_is_refused(client, app, google):
    finish(client, begin(client, google))
    with app.state.session_factory() as db:
        db.execute(select(User)).scalar_one().is_active = False
        db.commit()
    before = count(app, AuthSession)
    assert reason(finish(client, begin(client, google))) == "inactive"
    assert count(app, AuthSession) == before


@pytest.mark.parametrize("bad", ["https://evil.example", "//evil.example", "/dashboard.evil.example", "/dashboard/\\evil", "/login"])
def test_return_address_stays_on_the_dashboard(client, google, bad):
    assert finish(client, begin(client, google, bad)) == WEB + "/dashboard"


def test_closed_signup_and_missing_keys(tmp_path):
    from pbapi.main import create_app

    settings = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_STORAGE_DIR": str(tmp_path),
                              "PB_INLINE_WORKER": "0", "PB_ALLOW_SIGNUP": "0"})
    app = create_app(settings, create_tables=True)
    with TestClient(app) as c:
        assert c.get("/api/v1/auth/options").json() == {"google": False, "signup": False}
        assert reason(c.get(START, follow_redirects=False).headers["location"]) == "off"
        app.state.google = FakeGoogle()
        assert c.get("/api/v1/auth/options").json()["google"] is True
        assert reason(finish(c, begin(c, app.state.google))) == "closed"
        assert count(app, User) == 0


def test_sealed_values_cannot_be_changed_or_reused_elsewhere():
    value = seal("key", "a", {"x": 1}, 60)
    assert unseal("key", "a", value) == {"x": 1}
    for wrong in (unseal("key", "b", value), unseal("other", "a", value), unseal("key", "a", "A" + value), unseal("key", "a", seal("key", "a", {}, -5)),
                  unseal("key", "a", None), unseal("key", "a", "x.y.z")):
        assert wrong is None


def test_env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# note\nPB_A=1\nPB_EMPTY=\nPB_URL="postgresql://u:p=q@h/db"\n', encoding="utf-8")
    assert _env_file(path) == {"PB_A": "1", "PB_URL": "postgresql://u:p=q@h/db"}
    assert _env_file(tmp_path / "none") == {}


def test_secret_is_not_printed():
    s = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_GOOGLE_CLIENT_SECRET": "very-secret"})
    assert s.google_client_secret == "very-secret" and "very-secret" not in repr(s)
