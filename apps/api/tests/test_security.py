"""Sign-in limits, the session cookie and its forgery guard, and security headers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pbapi.ratelimit import AuthLimits, SlidingWindow

from conftest import PASSWORD, Session

DASHBOARD = "http://localhost:3100"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def clock(app) -> Clock:
    c = Clock()
    app.state.auth_limits = AuthLimits(account_failures=3, address_failures=5, window_s=900, signups_per_hour=4, clock=c)
    return c


def login(client: TestClient, email: str, password: str):
    return client.post("/api/v1/auth/login", json={"email": email, "password": password})


# ---------- sliding window ----------

def test_window_expires_and_resets():
    clock = Clock()
    w = SlidingWindow(2, 60, clock)
    w.hit("k")
    assert w.retry_after("k") == 0
    w.hit("k")
    assert w.retry_after("k") == 60
    clock.now += 30
    assert w.retry_after("k") == 30
    clock.now += 31
    assert w.retry_after("k") == 0
    w.hit("k")
    w.hit("k")
    w.reset("k")
    assert w.retry_after("k") == 0


# ---------- sign-in limits ----------

def test_account_pauses_after_failed_attempts(client, clock):
    Session(client, "a@example.test")
    for _ in range(3):
        assert login(client, "a@example.test", "wrong-password-here").status_code == 401
    r = login(client, "a@example.test", PASSWORD)      # right password, but the account is paused
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) == 900
    assert "Too many sign-in attempts" in r.json()["detail"]
    clock.now += 901
    assert login(client, "a@example.test", PASSWORD).status_code == 200


def test_success_clears_account_failures(client, clock):
    Session(client, "a@example.test")
    for _ in range(2):
        login(client, "a@example.test", "wrong-password-here")
    assert login(client, "a@example.test", PASSWORD).status_code == 200
    for _ in range(2):
        assert login(client, "a@example.test", "wrong-password-here").status_code == 401
    assert login(client, "a@example.test", PASSWORD).status_code == 200


def test_unknown_emails_count_against_the_address(client, clock):
    Session(client, "a@example.test")
    for i in range(5):    # different emails each time: the per-account limit never trips
        assert login(client, f"nobody{i}@example.test", PASSWORD).status_code == 401
    assert login(client, "a@example.test", PASSWORD).status_code == 429


def test_signups_per_address(client, clock):
    for i in range(4):
        r = client.post("/api/v1/auth/register", json={"email": f"u{i}@example.test", "name": "U", "password": PASSWORD})
        assert r.status_code == 201
    r = client.post("/api/v1/auth/register", json={"email": "u9@example.test", "name": "U", "password": PASSWORD})
    assert r.status_code == 429


# ---------- session cookie ----------

def test_login_sets_httponly_cookie(client):
    Session(client, "a@example.test")
    client.cookies.clear()
    r = login(client, "a@example.test", PASSWORD)
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("pbiq_session=")
    for part in ("HttpOnly", "Path=/api/v1", "SameSite=strict", "Max-Age=604800"):
        assert part.lower() in cookie.lower()
    assert "secure" not in cookie.lower()        # plain-HTTP test server


def test_cookie_is_secure_over_https(app):
    from pbapi.main import create_app

    settings = app.state.settings.with_(public_url="https://api.example.test")
    with TestClient(create_app(settings, create_tables=True)) as c:
        r = c.post("/api/v1/auth/register", json={"email": "s@example.test", "name": "S", "password": PASSWORD})
        assert "secure" in r.headers["set-cookie"].lower()
        assert r.headers["strict-transport-security"].startswith("max-age=")


def test_cookie_session_reads_without_origin_but_writes_need_it(client):
    a = Session(client, "a@example.test")
    client.cookies.clear()
    login(client, "a@example.test", PASSWORD)          # cookie now in the client's jar; no Bearer header below
    assert client.get("/api/v1/auth/me").status_code == 200
    body = {"name": "Renamed"}
    path = f"/api/v1/workspaces/{a.ws}"
    assert client.patch(path, json=body).status_code == 403                                      # no Origin
    assert client.patch(path, json=body, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.patch(path, json=body, headers={"Referer": "https://evil.example/x"}).status_code == 403
    assert client.patch(path, json=body, headers={"Origin": DASHBOARD}).status_code == 200
    assert client.patch(path, json=body, headers={"Referer": f"{DASHBOARD}/dashboard/settings"}).status_code == 200


def test_bearer_clients_need_no_origin(client):
    a = Session(client, "a@example.test")
    client.cookies.clear()
    assert a.patch(f"/workspaces/{a.ws}", {"name": "Renamed"}).status_code == 200


def test_logout_ends_cookie_session(client):
    Session(client, "a@example.test")
    client.cookies.clear()
    login(client, "a@example.test", PASSWORD)
    r = client.post("/api/v1/auth/logout", headers={"Origin": DASHBOARD})
    assert r.status_code == 204
    assert 'pbiq_session=""' in r.headers["set-cookie"] or "max-age=0" in r.headers["set-cookie"].lower()
    client.cookies.clear()
    assert client.get("/api/v1/auth/me").status_code == 401


# ---------- headers ----------

def test_cors_allows_credentials_for_listed_origins_only(client):
    ok = client.options("/api/v1/auth/me", headers={"Origin": DASHBOARD, "Access-Control-Request-Method": "GET"})
    assert ok.headers["access-control-allow-origin"] == DASHBOARD
    assert ok.headers["access-control-allow-credentials"] == "true"
    bad = client.options("/api/v1/auth/me", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers


def test_security_headers(client):
    r = client.get("/api/v1/health")
    assert r.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "strict-transport-security" not in r.headers
