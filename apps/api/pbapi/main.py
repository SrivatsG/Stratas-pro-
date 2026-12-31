"""Application factory. `pbapi.asgi:app` is the instance uvicorn serves."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from . import PIPELINE_VERSION, __version__
from .analytics import glossary
from .config import Settings, load_settings
from .db import Base, make_engine, make_session_factory
from .google import GoogleClient
from .pipeline.perception import Perception, default_perception
from .pipeline.runner import WorkerContext
from .ratelimit import AuthLimits
from .routers import auth, groups, insight_routes, matches, review, workspaces
from .storage import make_storage
from .worker import start_thread

log = logging.getLogger("pbapi")


def _validation_message(exc: RequestValidationError) -> str:
    parts = []
    for err in exc.errors()[:4]:
        where = ".".join(str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path"))
        message = str(err.get("msg", "invalid")).removeprefix("Value error, ")
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts) or "The request is not valid"


def create_app(settings: Settings | None = None, perception: Perception | None = None, create_tables: bool = False) -> FastAPI:
    settings = settings or load_settings()
    engine = make_engine(settings.database_url)
    if create_tables:
        Base.metadata.create_all(engine)
    session_factory = make_session_factory(engine)
    storage = make_storage(settings)
    glossary.load_glossary()   # fail at start-up, not on the first request, if the definitions file is broken
    worker_context = WorkerContext(settings=settings, session_factory=session_factory, storage=storage,
                                   perception=perception or default_perception)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = None
        if settings.inline_worker:
            _, stop = start_thread(worker_context)
            log.info("job worker running inside the API process")
        yield
        if stop is not None:
            stop.set()
        engine.dispose()

    app = FastAPI(title="Pickleball match intelligence API", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.storage = storage
    app.state.worker_context = worker_context
    app.state.auth_limits = AuthLimits(account_failures=settings.login_account_failures, address_failures=settings.login_address_failures,
                                       window_s=settings.login_window_s, signups_per_hour=settings.signups_per_hour)

    app.state.google = GoogleClient(settings.google_client_id, settings.google_client_secret,
                                    f"{settings.public_url}/api/v1/auth/google/callback")

    # Credentials are allowed so the browser sends the session cookie; origins are an explicit list, never "*".
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                       allow_headers=["Authorization", "Content-Type", "Range"],
                       expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "Content-Disposition"], max_age=600)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _validation_message(exc)})

    @app.middleware("http")
    async def _headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        if not request.url.path.startswith(("/docs", "/redoc", "/api/v1/media/")):   # docs load scripts; media opens in the browser's player
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        if settings.public_url.startswith("https://"):
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if not request.url.path.startswith("/api/v1/media/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    api = APIRouter(prefix="/api/v1")
    for module in (auth, workspaces, matches, groups, review, insight_routes):
        api.include_router(module.router)

    @api.get("/health", tags=["system"])
    def health() -> dict:
        with session_factory() as db:
            db.execute(text("SELECT 1"))
        return {"status": "ok", "api_version": __version__, "pipeline_version": PIPELINE_VERSION,
                "metric_version": glossary.metric_version(), "storage": storage.backend, "inline_worker": settings.inline_worker}

    app.include_router(api)
    return app
