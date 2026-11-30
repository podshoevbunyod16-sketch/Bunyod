"""ModelForge AI command-line interface powered by Typer and Rich."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from modelforge import __version__
from modelforge.config import get_settings
from modelforge.logging import configure_logging, get_logger

app = typer.Typer(
    name="modelforge",
    help="ModelForge AI — LLM fine-tuning, evaluation, inference, and MCP agent CLI.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _check_python_package(module_name: str) -> str:
    """Return availability status string for a Python module."""
    return "available" if importlib.util.find_spec(module_name) is not None else "not installed"


def _check_binary(binary_name: str) -> str:
    """Return availability status string for an OS executable."""
    return "available" if shutil.which(binary_name) is not None else "missing"


@app.callback()
def main_callback() -> None:
    """Configure structured logging for CLI invocations."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=settings.log_json)


@app.command()
def version() -> None:
    """Show ModelForge AI and Python runtime versions."""
    console.print(
        f"[bold cyan]ModelForge AI[/bold cyan] v{__version__} (Python {sys.version.split()[0]})"
    )


@app.command()
def doctor() -> None:
    """Inspect ML, inference, and sandbox runtime capabilities."""
    table = Table(title="ModelForge AI Environment Doctor")
    table.add_column("Component", style="bold")
    table.add_column("Kind")
    table.add_column("Status")

    python_checks = [
        ("transformers", "ML Core"),
        ("trl", "ML Training"),
        ("peft", "LoRA / PEFT"),
        ("datasets", "Datasets"),
        ("evaluate", "Evaluation"),
        ("unsloth", "GPU Fine-Tuning [gpu]"),
        ("bitsandbytes", "Quantization [gpu]"),
        ("vllm", "Inference [vllm]"),
        ("llama_cpp", "Edge Inference [llama-cpp]"),
        ("langchain", "Agent Orchestration"),
        ("mcp", "MCP SDK"),
    ]
    for pkg, kind in python_checks:
        status = _check_python_package(pkg)
        style = "green" if status == "available" else "yellow"
        table.add_row(pkg, kind, f"[{style}]{status}[/{style}]")

    for binary, kind in [
        ("docker", "Sandbox"),
        ("firejail", "Sandbox"),
        ("nsjail", "Sandbox"),
        ("ollama", "Local Inference"),
    ]:
        status = _check_binary(binary)
        style = "green" if status == "available" else "dim"
        table.add_row(binary, kind, f"[{style}]{status}[/{style}]")

    cuda_available = False
    if importlib.util.find_spec("torch") is not None:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    cuda_style = "green" if cuda_available else "yellow"
    table.add_row("cuda", "Accelerator", f"[{cuda_style}]{cuda_available}[/{cuda_style}]")

    console.print(table)


@app.command()
def serve(
    host: Annotated[str | None, typer.Option("--host", help="Bind host address.")] = None,
    port: Annotated[int | None, typer.Option("--port", help="Bind TCP port.")] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Start the ModelForge FastAPI server."""
    settings = get_settings()
    bind_host = host or settings.host
    bind_port = port or settings.port
    logger = get_logger("modelforge.cli")
    logger.info("starting_api_server", host=bind_host, port=bind_port, reload=reload)
    uvicorn.run("modelforge.api.main:app", host=bind_host, port=bind_port, reload=reload)


@app.command()
def train(
    model: Annotated[str, typer.Option("--model", help="Hugging Face or Unsloth model ID.")],
    dataset: Annotated[str, typer.Option("--dataset", help="Dataset path or Hugging Face ID.")],
    output_dir: Annotated[
        str, typer.Option("--output-dir", help="Checkpoint output directory.")
    ] = "./outputs",
    backend: Annotated[
        str, typer.Option("--backend", help="Training backend: auto|unsloth|hf.")
    ] = "auto",
    epochs: Annotated[int, typer.Option("--epochs", min=1, help="Number of training epochs.")] = 1,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate configuration without training.")
    ] = False,
) -> None:
    """Configure or launch an LLM fine-tuning job."""
    logger = get_logger("modelforge.cli")
    logger.info(
        "train_invoked",
        model=model,
        dataset=dataset,
        output_dir=output_dir,
        backend=backend,
        epochs=epochs,
        dry_run=dry_run,
    )
    console.print(
        f"[bold green]Training configuration ready:[/bold green] "
        f"model={model}, dataset={dataset}, backend={backend}, epochs={epochs}, dry_run={dry_run}"
    )
