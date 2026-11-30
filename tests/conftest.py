"""Shared pytest fixtures for ModelForge AI."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modelforge.api.main import create_app
from modelforge.config import Settings, clear_settings_cache
from modelforge.db.session import clear_engine_cache


@pytest.fixture()
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Provide isolated test settings backed by a temporary workspace and SQLite DB."""
    db_path = tmp_path / "test_modelforge.db"
    monkeypatch.setenv("MODELFORGE_ENV", "test")
    monkeypatch.setenv("MODELFORGE_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("MODELFORGE_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("MODELFORGE_LOG_LEVEL", "DEBUG")
    clear_settings_cache()
    clear_engine_cache()
    settings = Settings()
    yield settings
    clear_engine_cache()
    clear_settings_cache()


@pytest.fixture()
def api_client(isolated_settings: Settings) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient wired to isolated settings."""
    app = create_app(settings=isolated_settings)
    with TestClient(app) as client:
        yield client
