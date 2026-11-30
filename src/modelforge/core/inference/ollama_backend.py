"""HTTP adapter for local Ollama desktop/server inference."""

from __future__ import annotations

import httpx

from modelforge.config import get_settings
from modelforge.core.inference.base import (
    InferenceBackendError,
    InferenceBackendKind,
    InferenceRequest,
    InferenceResponse,
)
from modelforge.logging import get_logger

logger = get_logger("modelforge.inference.ollama")


class OllamaBackend:
    """Thin HTTP client over Ollama REST API (`/api/generate`, `/api/tags`)."""

    def __init__(self, base_url: str | None = None, timeout_seconds: float = 60.0) -> None:
        self.base_url = (base_url or get_settings().ollama_base_url).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def list_models(self) -> list[str]:
        """Return model names reported by the Ollama server."""
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=self.timeout_seconds)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise InferenceBackendError(f"Ollama request failed: {exc}") from exc

        payload = response.json()
        models = payload.get("models", [])
        return [str(item["name"]) for item in models if isinstance(item, dict) and "name" in item]

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Send non-streaming generation request to Ollama `/api/generate`."""
        body = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "top_p": request.top_p,
                "num_predict": request.max_tokens,
            },
        }
        try:
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json=body,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise InferenceBackendError(f"Ollama generation failed: {exc}") from exc

        data = response.json()
        text = str(data.get("response", ""))
        eval_count = data.get("eval_count")
        logger.info("ollama_generated", model=request.model, chars=len(text))
        return InferenceResponse(
            backend=InferenceBackendKind.OLLAMA,
            model=request.model,
            text=text,
            tokens_generated=int(eval_count) if eval_count is not None else None,
        )
