"""Unit tests for Typer CLI."""

from __future__ import annotations

import subprocess
import sys

from typer.testing import CliRunner

from modelforge import __version__
from modelforge.cli.main import app

runner = CliRunner()


def test_cli_module_entrypoint() -> None:
    """`python -m modelforge.cli --help` exits cleanly."""
    proc = subprocess.run(
        [sys.executable, "-m", "modelforge.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ModelForge AI" in proc.stdout


def test_cli_help() -> None:
    """CLI responds to --help with available subcommands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ModelForge AI" in result.output
    assert "doctor" in result.output
    assert "serve" in result.output
    assert "train" in result.output


def test_cli_version() -> None:
    """CLI version command displays current version."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_cli_doctor() -> None:
    """CLI doctor inspects environment without crashing."""
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "ModelForge AI Environment Doctor" in result.output
    assert "transformers" in result.output


def test_cli_train_dry_run() -> None:
    """CLI train --dry-run validates arguments cleanly."""
    result = runner.invoke(
        app,
        [
            "train",
            "--model",
            "unsloth/tinyllama",
            "--dataset",
            "./data/sample.jsonl",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "unsloth/tinyllama" in result.output
