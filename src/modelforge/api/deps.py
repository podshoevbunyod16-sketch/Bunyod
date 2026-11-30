"""FastAPI dependency providers."""

from __future__ import annotations

from collections.abc import Iterator

from sqlmodel import Session

from modelforge.config import Settings, get_settings
from modelforge.db.session import get_session


def get_settings_dep() -> Settings:
    """Provide application settings to FastAPI route handlers."""
    return get_settings()


def get_db_session() -> Iterator[Session]:
    """Provide a SQLModel database session for FastAPI endpoints."""
    yield from get_session(get_settings().database_url)
