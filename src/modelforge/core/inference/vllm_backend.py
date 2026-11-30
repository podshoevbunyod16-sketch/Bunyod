"""Thin wrapper around vLLM for high-throughput GPU inference."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from modelforge.core.inference.base import (
    InferenceBackendError,
    InferenceBackendKind,
    InferenceRequest,
    InferenceResponse,
)
from modelforge.logging import get_logger

logger = get_logger("modelforge.inference.vllm")


class VLLMBackend:
    """Adapter over `vllm.LLM` (installed via `uv sync --extra vllm`)."""

    def __init__(self, model: str, tensor_parallel_size: int = 1) -> None:
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        self._llm: Any | None = None

    @staticmethod
    def is_available() -> bool:
        """Return True when `vllm` is installed."""
        return importlib.util.find_spec("vllm") is not None

    def _ensure_engine(self) -> Any:
        if self._llm is not None:
            return self._llm
        if not self.is_available():
            raise InferenceBackendError(
                "vLLM is not installed. Install with `uv sync --extra vllm` on a CUDA host."
            )
        vllm_mod = importlib.import_module("vllm")
        self._llm = vllm_mod.LLM(
            model=self.model,
            tensor_parallel_size=self.tensor_parallel_size,
        )
        return self._llm

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Generate text using `vllm.LLM.generate`."""
        if not self.is_available() and self._llm is None:
            raise InferenceBackendError(
                "vLLM is not installed. Install with `uv sync --extra vllm` on a CUDA host."
            )
        vllm_mod = importlib.import_module("vllm")
        sampling_params = vllm_mod.SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
        )
        llm = self._ensure_engine()
        outputs = llm.generate([request.prompt], sampling_params)
        generated_text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        logger.info("vllm_generated", model=self.model, chars=len(generated_text))
        return InferenceResponse(
            backend=InferenceBackendKind.VLLM,
            model=self.model,
            text=str(generated_text),
        )
