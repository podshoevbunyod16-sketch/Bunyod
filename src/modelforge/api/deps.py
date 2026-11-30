"""FastAPI dependency providers."""

from __future__ import annotations

from modelforge.config import Settings, get_settings


def get_settings_dep() -> Settings:
    """Provide application settings to FastAPI route handlers."""
    return get_settings()
