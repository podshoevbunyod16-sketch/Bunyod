"""Database engine and session management via SQLModel."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from sqlalchemy import Engine
from sqlmodel import Session, SQLModel, create_engine

from modelforge.config import get_settings


@lru_cache(maxsize=8)
def get_engine(database_url: str | None = None) -> Engine:
    """Create or retrieve a cached SQLAlchemy engine for `database_url`."""
    url = database_url or get_settings().database_url
    connect_args: dict[str, Any] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(url, echo=False, connect_args=connect_args)


def clear_engine_cache() -> None:
    """Dispose and clear cached engines (primarily for tests)."""
    get_engine.cache_clear()


def init_db(database_url: str | None = None) -> None:
    """Create tables directly if not already present."""
    import modelforge.db.models  # noqa: F401

    engine = get_engine(database_url)
    SQLModel.metadata.create_all(engine)


def get_session(database_url: str | None = None) -> Iterator[Session]:
    """Yield a transactional SQLModel Session."""
    engine = get_engine(database_url)
    with Session(engine) as session:
        yield session
