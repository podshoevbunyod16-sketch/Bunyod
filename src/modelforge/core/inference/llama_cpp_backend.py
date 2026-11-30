"""Thin wrapper around llama-cpp-python for CPU and edge GGUF inference."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

from modelforge.core.inference.base import (
    InferenceBackendError,
    InferenceBackendKind,
    InferenceRequest,
    InferenceResponse,
)
from modelforge.logging import get_logger

logger = get_logger("modelforge.inference.llama_cpp")


class LlamaCppBackend:
    """Adapter over `llama_cpp.Llama` for local GGUF inference."""

    def __init__(self, model_path: str | Path, n_ctx: int = 2048, n_gpu_layers: int = 0) -> None:
        self.model_path = Path(model_path)
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self._client: Any | None = None

    @staticmethod
    def is_available() -> bool:
        """Return True when `llama_cpp` is installed."""
        return importlib.util.find_spec("llama_cpp") is not None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.is_available():
            raise InferenceBackendError(
                "llama-cpp-python is not installed. Install with `uv sync --extra llama-cpp`."
            )
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")
        llama_mod = importlib.import_module("llama_cpp")
        self._client = llama_mod.Llama(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            verbose=False,
        )
        return self._client

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Run text completion via `llama_cpp.Llama`."""
        client = self._ensure_client()
        raw = client(
            request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        choices = raw.get("choices", []) if isinstance(raw, dict) else []
        text = str(choices[0].get("text", "")) if choices else ""
        usage = raw.get("usage", {}) if isinstance(raw, dict) else {}
        completion_tokens = usage.get("completion_tokens")
        logger.info("llama_cpp_generated", model=str(self.model_path), chars=len(text))
        return InferenceResponse(
            backend=InferenceBackendKind.LLAMA_CPP,
            model=str(self.model_path),
            text=text,
            tokens_generated=int(completion_tokens) if completion_tokens is not None else None,
        )
