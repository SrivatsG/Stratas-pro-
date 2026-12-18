from __future__ import annotations

from datetime import timedelta

from sqlalchemy import update

from conftest import PASSWORD, Session
from pbapi.db import utcnow
from pbapi.models import AuthSession


def test_register_login_me_logout(client):
    a = Session(client, "a@example.test", "Ana")
    me = a.get("/auth/me").json()
    assert me["user"]["email"] == "a@example.test" and me["workspaces"][0]["role"] == "owner"

    r = client.post("/api/v1/auth/login", json={"email": "A@Example.test", "password": PASSWORD})
    assert r.status_code == 200 and r.json()["token"] != a.token
    assert client.post("/api/v1/auth/login", json={"email": "a@example.test", "password": "wrong-password-here"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": "nobody@example.test", "password": PASSWORD}).status_code == 401

    assert a.post("/auth/logout").status_code == 204
    assert a.get("/auth/me").status_code == 401


def test_register_rejects_bad_input(client):
    post = lambda **body: client.post("/api/v1/auth/register", json=body)
    assert post(email="x@example.test", name="X", password="short").status_code == 422
    assert post(email="not-an-email", name="X", password=PASSWORD).status_code == 422
    assert post(email="x@example.test", name="X", password=PASSWORD, admin=True).status_code == 422   # unknown field
    assert post(email="x@example.test", name="X", password=PASSWORD).status_code == 201
    assert post(email="X@example.test", name="X", password=PASSWORD).status_code == 409


def test_no_token_or_expired_token_is_rejected(client, app):
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer nope"}).status_code == 401
    a = Session(client, "a@example.test")
    with app.state.session_factory() as db:
        db.execute(update(AuthSession).values(expires_at=utcnow() - timedelta(minutes=1)))
        db.commit()
    assert a.get("/auth/me").status_code == 401


def test_passwords_are_not_stored_or_returned(client, app):
    a = Session(client, "a@example.test")
    from pbapi.models import User
    with app.state.session_factory() as db:
        stored = db.get(User, a.user["id"]).password_hash
    assert PASSWORD not in stored and stored.startswith("scrypt$")
    assert "password" not in str(a.get("/auth/me").json())


def test_workspaces_are_isolated(client):
    a, b = Session(client, "a@example.test"), Session(client, "b@example.test")
    match = a.new_match()
    for path in (f"/matches/{match['id']}", f"/matches/{match['id']}/rallies", f"/matches/{match['id']}/metrics",
                 f"/matches/{match['id']}/report", f"/workspaces/{a.ws}/matches", f"/workspaces/{a.ws}/audit", f"/workspaces/{a.ws}"):
        assert b.get(path).status_code == 404, path
    assert b.patch(f"/matches/{match['id']}", {"event": "hijack"}).status_code == 404
    assert b.delete(f"/matches/{match['id']}", {"confirm": "delete"}).status_code == 404
    assert b.post(f"/workspaces/{a.ws}/matches", {"team_us": [{"name": "A"}, {"name": "B"}], "team_them": [{"name": "C"}, {"name": "D"}],
                                                   "rights_confirmed": True}).status_code == 404
    assert b.get(f"/workspaces/{b.ws}/matches").json() == []


def test_roles(client):
    owner, viewer, analyst = Session(client, "o@example.test"), Session(client, "v@example.test"), Session(client, "an@example.test")
    assert owner.post(f"/workspaces/{owner.ws}/members", {"email": "v@example.test", "role": "viewer"}).status_code == 201
    assert owner.post(f"/workspaces/{owner.ws}/members", {"email": "an@example.test", "role": "analyst"}).status_code == 201
    assert owner.post(f"/workspaces/{owner.ws}/members", {"email": "ghost@example.test", "role": "viewer"}).status_code == 404
    assert owner.post(f"/workspaces/{owner.ws}/members", {"email": "v@example.test", "role": "owner"}).status_code == 422
    match = owner.new_match()

    assert viewer.get(f"/matches/{match['id']}").status_code == 200
    assert viewer.patch(f"/matches/{match['id']}", {"event": "x"}).status_code == 403
    assert viewer.post(f"/matches/{match['id']}/rallies", {"start_ms": 0, "end_ms": 5000}).status_code == 403
    assert viewer.post(f"/workspaces/{owner.ws}/members", {"email": "an@example.test", "role": "coach"}).status_code == 403

    assert analyst.patch(f"/matches/{match['id']}", {"event": "Edited"}).status_code == 200
    assert analyst.delete(f"/matches/{match['id']}", {"confirm": "delete"}).status_code == 403     # owner only
    assert analyst.patch(f"/workspaces/{owner.ws}", {"training_opt_in": True}).status_code == 403

    assert owner.delete(f"/workspaces/{owner.ws}/members/{viewer.user['id']}").status_code == 204
    assert viewer.get(f"/matches/{match['id']}").status_code == 404
    assert owner.delete(f"/workspaces/{owner.ws}/members/{owner.user['id']}").status_code == 422   # cannot remove the owner
    assert len(owner.get(f"/workspaces/{owner.ws}/members").json()) == 2


def test_signup_can_be_closed(tmp_path):
    from fastapi.testclient import TestClient
    from pbapi.config import load_settings
    from pbapi.main import create_app

    settings = load_settings({"PB_ENV": "test", "PB_SECRET_KEY": "k" * 40, "PB_DATABASE_URL": "sqlite://", "PB_STORAGE_DIR": str(tmp_path),
                              "PB_INLINE_WORKER": "0", "PB_ALLOW_SIGNUP": "0"})
    with TestClient(create_app(settings, create_tables=True)) as c:
        assert c.post("/api/v1/auth/register", json={"email": "x@example.test", "name": "X", "password": PASSWORD}).status_code == 403


def test_prod_requires_secret_and_database():
    import pytest
    from pbapi.config import load_settings

    with pytest.raises(RuntimeError, match="PB_SECRET_KEY"):
        load_settings({"PB_ENV": "prod"})
    with pytest.raises(RuntimeError, match="PB_DATABASE_URL"):
        load_settings({"PB_ENV": "prod", "PB_SECRET_KEY": "k" * 40})


def test_health(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok" and body["metric_version"].startswith("metrics-")
