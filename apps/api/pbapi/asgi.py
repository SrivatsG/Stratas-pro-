"""ASGI entry point: `uvicorn pbapi.asgi:app`. Applies pending migrations first when PB_AUTO_MIGRATE is on (default outside prod)."""

from __future__ import annotations

import logging
import os

from .config import load_settings
from .main import create_app
from .migrate import upgrade

logging.basicConfig(level=os.environ.get("PB_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

settings = load_settings()
if os.environ.get("PB_AUTO_MIGRATE", "0" if settings.env == "prod" else "1").lower() in {"1", "true", "yes", "on"}:
    upgrade(settings.database_url)
app = create_app(settings)
