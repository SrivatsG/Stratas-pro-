"""Settings, read once from environment variables (see apps/api/.env.example).

Nothing secret has a default in source: in dev the signing key is generated on first start and
kept in the local var folder; in production PB_SECRET_KEY must be set.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = API_ROOT.parents[1]
VAR_DIR = API_ROOT / "var"

GIB = 1024 ** 3


def _flag(value: str | None, default: bool) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    env: str = "dev"                                  # dev | test | prod
    database_url: str = ""
    storage_backend: str = "local"                    # local | s3
    storage_dir: Path = VAR_DIR / "storage"
    library_dir: Path | None = None                   # folder of existing videos, read in place and never changed (local storage)
    s3_bucket: str = ""
    s3_endpoint: str = ""                             # e.g. http://minio:9000; empty for AWS
    s3_public_endpoint: str = ""                      # endpoint the browser can reach, when it differs
    s3_region: str = "ap-south-1"
    secret_key: str = ""
    public_url: str = "http://localhost:8000"         # how the browser reaches this API
    cors_origins: tuple[str, ...] = ("http://localhost:3100", "http://localhost:3000")
    token_ttl_hours: int = 24 * 7
    url_ttl_seconds: int = 6 * 3600                   # signed upload / media links
    max_upload_bytes: int = 8 * GIB
    max_duration_s: int = 3 * 3600
    inline_worker: bool = True                        # run the job worker inside the API process
    models_file: Path | None = None                   # JSON: component -> checkpoint (see docs/runbooks)
    work_dir: Path = VAR_DIR / "work"                 # scratch space for jobs
    job_max_attempts: int = 3
    job_stale_seconds: int = 15 * 60                  # a running job with no heartbeat for this long is retried
    device: str = "auto"
    allow_signup: bool = True                         # open registration; turn off once the pilot users exist
    login_account_failures: int = 5                   # failed sign-ins per email within login_window_s, then wait
    login_address_failures: int = 30                  # failed sign-ins per client address within login_window_s
    login_window_s: int = 15 * 60
    signups_per_hour: int = 20                        # new accounts per client address per hour
    web_url: str = ""                                 # the dashboard's address, where Google sign-in returns to
    google_client_id: str = ""                        # both empty = no Google sign-in
    google_client_secret: str = field(default="", repr=False)
    extra: dict = field(default_factory=dict)

    @property
    def secure_cookies(self) -> bool:
        """Mark the session cookie Secure whenever the API is served over HTTPS."""
        return self.public_url.startswith("https://")

    def with_(self, **changes) -> "Settings":
        return replace(self, **changes)


def _dev_secret() -> str:
    path = VAR_DIR / "secret.key"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(48)
    path.write_text(key, encoding="utf-8")
    return key


def _env_file(path: Path) -> dict[str, str]:
    """NAME=value lines of a local .env file. Empty values count as not set."""
    if not path.is_file():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8-sig").splitlines()
             if "=" in line and not line.lstrip().startswith("#"))
    return {k.strip(): v.strip().strip("\"'") for k, v in pairs if v.strip().strip("\"'")}


def load_settings(env: dict[str, str] | None = None) -> Settings:
    # the real environment wins over apps/api/.env
    e = {**_env_file(API_ROOT / ".env"), **os.environ} if env is None else env
    mode = e.get("PB_ENV", "dev")
    secret = e.get("PB_SECRET_KEY", "")
    if not secret:
        if mode == "prod":
            raise RuntimeError("PB_SECRET_KEY must be set when PB_ENV=prod")
        secret = _dev_secret()
    database_url = e.get("PB_DATABASE_URL", "")
    if not database_url:
        if mode == "prod":
            raise RuntimeError("PB_DATABASE_URL must be set when PB_ENV=prod")
        VAR_DIR.mkdir(parents=True, exist_ok=True)
        database_url = f"sqlite:///{(VAR_DIR / 'dev.db').as_posix()}"
    models = e.get("PB_MODELS_FILE", "")
    origins = tuple(o.strip() for o in e.get("PB_CORS_ORIGINS", "").split(",") if o.strip())
    defaults = Settings()
    return Settings(
        env=mode,
        database_url=database_url,
        storage_backend=e.get("PB_STORAGE", "local"),
        storage_dir=Path(e.get("PB_STORAGE_DIR", str(defaults.storage_dir))),
        library_dir=Path(e["PB_LIBRARY_DIR"]) if e.get("PB_LIBRARY_DIR") else None,
        s3_bucket=e.get("PB_S3_BUCKET", ""),
        s3_endpoint=e.get("PB_S3_ENDPOINT", ""),
        s3_public_endpoint=e.get("PB_S3_PUBLIC_ENDPOINT", ""),
        s3_region=e.get("PB_S3_REGION", defaults.s3_region),
        secret_key=secret,
        public_url=e.get("PB_PUBLIC_URL", defaults.public_url).rstrip("/"),
        cors_origins=origins or defaults.cors_origins,
        token_ttl_hours=int(e.get("PB_TOKEN_TTL_HOURS", defaults.token_ttl_hours)),
        url_ttl_seconds=int(e.get("PB_URL_TTL_SECONDS", defaults.url_ttl_seconds)),
        max_upload_bytes=int(float(e.get("PB_MAX_UPLOAD_GB", defaults.max_upload_bytes / GIB)) * GIB),
        max_duration_s=int(e.get("PB_MAX_DURATION_S", defaults.max_duration_s)),
        inline_worker=_flag(e.get("PB_INLINE_WORKER"), mode != "prod"),
        models_file=Path(models) if models else None,
        work_dir=Path(e.get("PB_WORK_DIR", str(defaults.work_dir))),
        job_max_attempts=int(e.get("PB_JOB_MAX_ATTEMPTS", defaults.job_max_attempts)),
        job_stale_seconds=int(e.get("PB_JOB_STALE_SECONDS", defaults.job_stale_seconds)),
        device=e.get("PB_DEVICE", "auto"),
        allow_signup=_flag(e.get("PB_ALLOW_SIGNUP"), True),
        login_account_failures=int(e.get("PB_LOGIN_ACCOUNT_FAILURES", defaults.login_account_failures)),
        login_address_failures=int(e.get("PB_LOGIN_ADDRESS_FAILURES", defaults.login_address_failures)),
        login_window_s=int(e.get("PB_LOGIN_WINDOW_S", defaults.login_window_s)),
        signups_per_hour=int(e.get("PB_SIGNUPS_PER_HOUR", defaults.signups_per_hour)),
        web_url=(e.get("PB_WEB_URL", "") or (origins or defaults.cors_origins)[0]).rstrip("/"),
        google_client_id=e.get("PB_GOOGLE_CLIENT_ID", "").strip(),
        google_client_secret=e.get("PB_GOOGLE_CLIENT_SECRET", "").strip(),
    )
