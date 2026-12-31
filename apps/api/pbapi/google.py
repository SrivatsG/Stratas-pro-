"""Sign in with Google: the OpenID Connect authorization-code flow, run entirely by the API.

The browser is only redirected; no Google script runs on our pages and the client secret never
leaves the server. `state` ties the answer to the browser that asked, `nonce` ties the identity to
this one sign-in, and PKCE makes a stolen code useless. Only the basic identity scopes are asked
for, and no Google token is kept.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlencode

ISSUERS = {"https://accounts.google.com", "accounts.google.com"}
CLOCK_SKEW_S = 60


class GoogleError(Exception):
    """Google did not confirm who this is. The message is for the log, not for the visitor."""


@dataclass(frozen=True)
class GoogleIdentity:
    sub: str       # Google's permanent id for the account; the email can change, this cannot
    email: str
    name: str


def challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")


def _claims(id_token: str) -> dict:
    try:
        payload = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (AttributeError, IndexError, ValueError) as exc:
        raise GoogleError("unreadable ID token") from exc
    if not isinstance(claims, dict):
        raise GoogleError("unreadable ID token")
    return claims


class GoogleClient:
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth"
    token_url = "https://oauth2.googleapis.com/token"

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id, self.client_secret, self.redirect_uri = client_id, client_secret, redirect_uri

    @property
    def enabled(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def authorize_url(self, state: str, nonce: str, verifier: str) -> str:
        return self.auth_url + "?" + urlencode({
            "client_id": self.client_id, "redirect_uri": self.redirect_uri, "response_type": "code", "scope": "openid email profile",
            "state": state, "nonce": nonce, "code_challenge": challenge(verifier), "code_challenge_method": "S256",
            "prompt": "select_account"})

    def exchange(self, code: str, verifier: str) -> str:
        """Trade the one-time code for an ID token, directly with Google."""
        body = urlencode({"code": code, "client_id": self.client_id, "client_secret": self.client_secret,
                          "redirect_uri": self.redirect_uri, "grant_type": "authorization_code", "code_verifier": verifier}).encode()
        request = urllib.request.Request(self.token_url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:
                answer = json.loads(reply.read(200_000))
        except urllib.error.HTTPError as exc:
            # Google's short error code ("invalid_client", "invalid_grant") says what to fix and holds nothing secret.
            try:
                reason = str(json.loads(exc.read(10_000)).get("error", ""))[:100]
            except (ValueError, AttributeError):
                reason = ""
            raise GoogleError(f"code refused (HTTP {exc.code} {reason})") from exc
        except (OSError, ValueError) as exc:
            raise GoogleError(f"no usable answer: {type(exc).__name__}") from exc
        token = answer.get("id_token") if isinstance(answer, dict) else None
        if not token:
            raise GoogleError("no ID token in the answer")
        return token

    def identity(self, id_token: str, nonce: str) -> GoogleIdentity:
        """Check the token's claims. It came straight from Google over TLS, which stands in for checking
        its signature (OpenID Connect Core 3.1.3.7); never pass a token that came from a browser."""
        c = _claims(id_token)
        if c.get("iss") not in ISSUERS or c.get("aud") != self.client_id:
            raise GoogleError("ID token is not for this app")
        if not isinstance(c.get("exp"), (int, float)) or c["exp"] < time.time() - CLOCK_SKEW_S:
            raise GoogleError("ID token has expired")
        if not nonce or c.get("nonce") != nonce:
            raise GoogleError("ID token belongs to another sign-in")
        sub, email = c.get("sub"), c.get("email")
        if not isinstance(sub, str) or not sub or not isinstance(email, str) or "@" not in email or len(email) > 320:
            raise GoogleError("ID token has no account or email")
        if c.get("email_verified") is not True:
            raise GoogleError("Google has not verified this email")
        name = c.get("name") if isinstance(c.get("name"), str) else ""
        return GoogleIdentity(sub=sub, email=email.lower(), name=(name.strip() or email.split("@")[0])[:200])
