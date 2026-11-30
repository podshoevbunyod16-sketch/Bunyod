"""Inference generation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from modelforge.core.inference import (
    InferenceBackendError,
    InferenceBackendKind,
    InferenceRequest,
    InferenceResponse,
    LlamaCppBackend,
    OllamaBackend,
    VLLMBackend,
)

router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/generate", response_model=InferenceResponse)
def generate_completion(payload: InferenceRequest) -> InferenceResponse:
    """Dispatch text generation to Ollama, llama-cpp-python, or vLLM."""
    try:
        if payload.backend == InferenceBackendKind.OLLAMA:
            return OllamaBackend().generate(payload)
        if payload.backend == InferenceBackendKind.LLAMA_CPP:
            return LlamaCppBackend(model_path=payload.model).generate(payload)
        if payload.backend == InferenceBackendKind.VLLM:
            return VLLMBackend(model=payload.model).generate(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InferenceBackendError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raise HTTPException(status_code=400, detail=f"Unsupported backend: {payload.backend}")
