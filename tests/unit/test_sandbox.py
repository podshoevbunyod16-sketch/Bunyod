"""Unit tests for the Docker/Firejail/nsjail sandbox module."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from modelforge.security import (
    SandboxBackend,
    SandboxConfig,
    SandboxUnavailableError,
    build_sandbox_command,
    detect_sandbox_backend,
    run_in_sandbox,
)


def test_build_docker_sandbox_command_hardened(tmp_path: Path) -> None:
    """Docker sandbox command enforces read-only root, no network, and dropped caps."""
    cfg = SandboxConfig(
        backend=SandboxBackend.DOCKER,
        workdir=tmp_path,
        memory_limit="256m",
        pids_limit=32,
        network_enabled=False,
    )
    cmd = build_sandbox_command(["python3", "-c", "print(1)"], cfg, SandboxBackend.DOCKER)
    assert cmd[:4] == ["docker", "run", "--rm", "--cap-drop=ALL"]
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert cmd[-3:] == ["python3", "-c", "print(1)"]


def test_build_firejail_and_nsjail_commands(tmp_path: Path) -> None:
    """Firejail and nsjail commands apply network and privilege restrictions."""
    cfg = SandboxConfig(workdir=tmp_path, network_enabled=False)

    fj = build_sandbox_command(["echo", "hi"], cfg, SandboxBackend.FIREJAIL)
    assert fj[0] == "firejail"
    assert "--net=none" in fj
    assert "--nonewprivs" in fj
    assert "--caps.drop=all" in fj

    ns = build_sandbox_command(["echo", "hi"], cfg, SandboxBackend.NSJAIL)
    assert ns[0] == "nsjail"
    assert "--disable_clone_newnet" not in ns
    assert ns[-2:] == ["echo", "hi"]


def test_sandbox_refuses_empty_command_and_missing_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox refuses empty commands and fails closed when no isolation binary exists."""
    with pytest.raises(ValueError, match="cannot be empty"):
        run_in_sandbox([])

    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(SandboxUnavailableError, match="No supported sandbox backend"):
        detect_sandbox_backend(SandboxBackend.AUTO)


def test_run_in_sandbox_success_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_in_sandbox returns captured output and marks timeouts cleanly."""
    monkeypatch.setattr(
        "shutil.which",
        lambda name: "/usr/bin/firejail" if name == "firejail" else None,
    )

    def _fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["firejail"],
            returncode=0,
            stdout="sandboxed ok\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    cfg = SandboxConfig(workdir=tmp_path)
    result = run_in_sandbox(["python3", "--version"], cfg)
    assert result.backend_used == SandboxBackend.FIREJAIL
    assert result.returncode == 0
    assert result.stdout == "sandboxed ok\n"
    assert result.timed_out is False

    def _fake_timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=["firejail"], timeout=5, output=b"partial", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_timeout)
    timeout_res = run_in_sandbox(["sleep", "60"], cfg)
    assert timeout_res.timed_out is True
    assert timeout_res.returncode == -1
    assert timeout_res.stdout == "partial"
