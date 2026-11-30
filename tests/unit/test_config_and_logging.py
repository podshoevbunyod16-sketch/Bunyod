"""Unit tests for configuration and structured logging."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from modelforge.config import clear_settings_cache, get_settings
from modelforge.logging import configure_logging, get_logger


def test_settings_defaults_and_secret_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings load from env and keep secrets masked via SecretStr."""
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token")
    monkeypatch.setenv("MODELFORGE_WORKSPACE_DIR", str(tmp_path / "ws"))
    monkeypatch.setenv("MODELFORGE_ENV", "staging")
    clear_settings_cache()

    settings = get_settings()
    assert settings.env == "staging"
    assert settings.workspace_dir == tmp_path / "ws"
    assert settings.hf_token is not None
    assert "hf_super_secret_token" not in repr(settings.hf_token)
    assert settings.hf_token.get_secret_value() == "hf_super_secret_token"

    # Cached instance returns the exact same object until cleared.
    assert get_settings() is settings
    clear_settings_cache()
    assert get_settings() is not settings


def test_configure_logging_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    """Structured logger emits valid JSON records when json_logs=True."""
    configure_logging(log_level="INFO", json_logs=True)
    logger = get_logger("modelforge.test", component="unit")
    logger.info("hello_modelforge", step=1)

    logging.shutdown()
    captured = capsys.readouterr()
    lines = [line for line in captured.err.strip().splitlines() if line.strip()]
    assert lines, "Expected JSON log line on stderr"
    payload = json.loads(lines[-1])
    assert payload["event"] == "hello_modelforge"
    assert payload["component"] == "unit"
    assert payload["step"] == 1
    assert payload["level"] == "info"
