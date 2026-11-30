"""FastAPI application entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from modelforge import __version__
from modelforge.api.deps import get_settings_dep
from modelforge.api.routes import (
    datasets_router,
    inference_router,
    models_router,
    training_router,
)
from modelforge.config import Settings, get_settings
from modelforge.db.session import init_db
from modelforge.logging import configure_logging, get_logger


class HealthResponse(BaseModel):
    """Health check payload."""

    status: str
    service: str
    version: str
    environment: str


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize structured logging, database schema, and lifecycle hooks."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=settings.log_json)
    init_db(settings.database_url)
    logger = get_logger("modelforge.api")
    logger.info("api_startup", env=settings.env, version=__version__)
    yield
    logger.info("api_shutdown")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or get_settings()

    application = FastAPI(
        title="ModelForge AI API",
        version=__version__,
        description="Production-ready LLM fine-tuning, evaluation, inference, and MCP platform.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    @application.get("/api/v1/health", response_model=HealthResponse, tags=["system"])
    def health(
        current_settings: Annotated[Settings, Depends(get_settings_dep)],
    ) -> HealthResponse:
        """Return service health status."""
        return HealthResponse(
            status="ok",
            service="modelforge",
            version=__version__,
            environment=current_settings.env,
        )

    application.include_router(training_router, prefix="/api/v1")
    application.include_router(models_router, prefix="/api/v1")
    application.include_router(datasets_router, prefix="/api/v1")
    application.include_router(inference_router, prefix="/api/v1")

    return application


app = create_app()
