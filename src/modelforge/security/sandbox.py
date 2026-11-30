"""OS/Container sandbox wrapper supporting Docker, Firejail, and nsjail."""

from __future__ import annotations

import shutil
import subprocess  # nosec B404
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from modelforge.logging import get_logger

logger = get_logger("modelforge.security.sandbox")


class SandboxBackend(StrEnum):
    """Supported real isolation backends (no in-process restricted subprocess)."""

    AUTO = "auto"
    DOCKER = "docker"
    FIREJAIL = "firejail"
    NSJAIL = "nsjail"


class SandboxUnavailableError(RuntimeError):
    """Raised when no supported isolation binary is available on the host."""


class SandboxConfig(BaseModel):
    """Configuration for executing untrusted commands inside a real sandbox."""

    backend: SandboxBackend = SandboxBackend.AUTO
    image: str = Field(default="python:3.11-slim", min_length=1)
    workdir: Path = Field(default_factory=Path.cwd)
    timeout_seconds: int = Field(default=30, ge=1, le=600)
    memory_limit: str = Field(default="512m", min_length=1)
    cpus: float = Field(default=1.0, gt=0.0, le=64.0)
    pids_limit: int = Field(default=64, ge=8, le=4096)
    network_enabled: bool = False
    read_only_root: bool = True


class SandboxResult(BaseModel):
    """Captured output and exit status from a sandboxed command."""

    backend_used: SandboxBackend
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def detect_sandbox_backend(preferred: SandboxBackend = SandboxBackend.AUTO) -> SandboxBackend:
    """Resolve an available sandbox binary; refuse unsafe fallback if absent."""
    candidates: list[SandboxBackend] = (
        [SandboxBackend.DOCKER, SandboxBackend.FIREJAIL, SandboxBackend.NSJAIL]
        if preferred == SandboxBackend.AUTO
        else [preferred]
    )
    for candidate in candidates:
        if shutil.which(candidate.value) is not None:
            return candidate

    searched = ", ".join(c.value for c in candidates)
    raise SandboxUnavailableError(
        f"No supported sandbox backend found on PATH (checked: {searched}). "
        "Install Docker, Firejail, or nsjail to execute untrusted code safely."
    )


def build_sandbox_command(
    command: Sequence[str],
    config: SandboxConfig,
    backend: SandboxBackend,
) -> list[str]:
    """Construct strict CLI arguments for Docker, Firejail, or nsjail."""
    if not command:
        raise ValueError("Sandbox command cannot be empty.")

    resolved_workdir = str(config.workdir.resolve())

    if backend == SandboxBackend.DOCKER:
        args = [
            "docker",
            "run",
            "--rm",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--pids-limit",
            str(config.pids_limit),
            "--memory",
            config.memory_limit,
            "--cpus",
            str(config.cpus),
            "-v",
            f"{resolved_workdir}:/workspace:rw",
            "-w",
            "/workspace",
        ]
        if config.read_only_root:
            args.extend(
                [
                    "--read-only",
                    "--tmpfs",
                    "/tmp:rw,noexec,nosuid,size=64m",  # noqa: S108  # nosec B108
                ]
            )
        if not config.network_enabled:
            args.append("--network=none")
        args.append(config.image)
        args.extend(command)
        return args

    if backend == SandboxBackend.FIREJAIL:
        args = [
            "firejail",
            "--quiet",
            "--noprofile",
            "--private-tmp",
            "--nogroups",
            "--nonewprivs",
            "--caps.drop=all",
            f"--whitelist={resolved_workdir}",
        ]
        if not config.network_enabled:
            args.append("--net=none")
        args.extend(command)
        return args

    if backend == SandboxBackend.NSJAIL:
        args = [
            "nsjail",
            "--mode",
            "o",
            "--time_limit",
            str(config.timeout_seconds),
            "--disable_proc",
            "--cwd",
            "/workspace",
            "--bindmount",
            f"{resolved_workdir}:/workspace",
        ]
        if config.network_enabled:
            args.append("--disable_clone_newnet")
        args.append("--")
        args.extend(command)
        return args

    raise ValueError(f"Unsupported concrete sandbox backend: {backend}")


def run_in_sandbox(
    command: Sequence[str],
    config: SandboxConfig | None = None,
) -> SandboxResult:
    """Execute a command inside Docker, Firejail, or nsjail with timeout enforcement."""
    cfg = config or SandboxConfig()
    if not command:
        raise ValueError("Sandbox command cannot be empty.")

    backend = detect_sandbox_backend(cfg.backend)
    full_command = build_sandbox_command(command, cfg, backend)

    logger.info(
        "sandbox_exec_start",
        backend=backend.value,
        timeout=cfg.timeout_seconds,
        network_enabled=cfg.network_enabled,
    )

    try:
        completed = subprocess.run(  # noqa: S603  # nosec B603
            full_command,
            shell=False,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            check=False,
        )
        return SandboxResult(
            backend_used=backend,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout_text = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr_text = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        logger.warning("sandbox_exec_timeout", backend=backend.value, timeout=cfg.timeout_seconds)
        return SandboxResult(
            backend_used=backend,
            returncode=-1,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=True,
        )
