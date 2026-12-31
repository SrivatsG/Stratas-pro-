"""Password hashing, session tokens, signed links and signed cookie values. Standard library only."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

_N, _R, _P, _LEN = 2 ** 14, 8, 1, 32


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=_LEN)
    return f"scrypt${_N}${_R}${_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = _unb64(digest)
        got = hashlib.scrypt(password.encode(), salt=_unb64(salt), n=int(n), r=int(r), p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


def new_token() -> tuple[str, str]:
    """A bearer token for the client and the hash that is stored."""
    token = secrets.token_urlsafe(32)
    return token, token_hash(token)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def sign(secret: str, purpose: str, subject: str, expires: int) -> str:
    message = f"{purpose}:{subject}:{expires}".encode()
    return _b64(hmac.new(secret.encode(), message, hashlib.sha256).digest())


def signed_query(secret: str, purpose: str, subject: str, ttl_seconds: int) -> str:
    expires = int(time.time()) + ttl_seconds
    return f"expires={expires}&sig={sign(secret, purpose, subject, expires)}"


def check_signature(secret: str, purpose: str, subject: str, expires: int, sig: str) -> bool:
    if expires < int(time.time()):
        return False
    return hmac.compare_digest(sign(secret, purpose, subject, expires), sig)


def seal(secret: str, purpose: str, data: dict, ttl_seconds: int) -> str:
    """A short-lived value the browser holds for us: readable, but not changeable, and only valid for `purpose`."""
    body, expires = _b64(json.dumps(data).encode()), int(time.time()) + ttl_seconds
    return f"{body}.{expires}.{sign(secret, purpose, body, expires)}"


def unseal(secret: str, purpose: str, value: str | None) -> dict | None:
    try:
        body, expires, sig = (value or "").split(".")
        if not check_signature(secret, purpose, body, int(expires), sig):
            return None
        return json.loads(_unb64(body))
    except (ValueError, TypeError):
        return None
