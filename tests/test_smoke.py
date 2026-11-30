"""Smoke tests for ModelForge AI bootstrap."""

from __future__ import annotations

import modelforge


def test_import_modelforge() -> None:
    """Package imports cleanly and exposes semantic version."""
    assert isinstance(modelforge.__version__, str)
    assert modelforge.__version__ == "0.1.0"
