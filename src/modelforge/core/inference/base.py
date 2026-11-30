"""Shared inference schemas and backend protocol."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field


class InferenceBackendKind(StrEnum):
    """Supported inference engines."""

    VLLM = "vllm"
    LLAMA_CPP = "llama_cpp"
    OLLAMA = "ollama"


class InferenceBackendError(RuntimeError):
    """Raised when an inference backend is unavailable or fails."""


class InferenceRequest(BaseModel):
    """Normalized text generation request."""

    model: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    backend: InferenceBackendKind = InferenceBackendKind.OLLAMA


class InferenceResponse(BaseModel):
    """Normalized text generation response."""

    backend: InferenceBackendKind
    model: str
    text: str
    tokens_generated: int | None = None


class InferenceEngine(Protocol):
    """Protocol implemented by inference backend adapters."""

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Generate completion text for `request`."""
        ...
