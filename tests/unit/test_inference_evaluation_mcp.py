"""Unit tests for inference backends, evaluation, and MCP client."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from modelforge.agents import (
    MCPClientWrapper,
    MCPServerConfig,
    MCPToolInfo,
    to_langchain_tool_specs,
)
from modelforge.core.evaluation import (
    evaluate_classification,
    evaluate_perplexity_from_loss,
    run_hf_metric,
)
from modelforge.core.inference import (
    InferenceBackendError,
    InferenceBackendKind,
    InferenceRequest,
    LlamaCppBackend,
    OllamaBackend,
    VLLMBackend,
)


def test_vllm_and_llama_cpp_unavailable_raise_clean_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM and llama-cpp backends raise actionable errors when optional packages are absent."""
    req = InferenceRequest(model="demo", prompt="Салом!")

    monkeypatch.setattr(VLLMBackend, "is_available", staticmethod(lambda: False))
    vllm = VLLMBackend(model="demo")
    with pytest.raises(InferenceBackendError, match="vLLM is not installed"):
        vllm.generate(req)

    monkeypatch.setattr(LlamaCppBackend, "is_available", staticmethod(lambda: False))
    llama = LlamaCppBackend(model_path=tmp_path / "missing.gguf")
    with pytest.raises(InferenceBackendError, match="llama-cpp-python is not installed"):
        llama.generate(req)

    monkeypatch.setattr(LlamaCppBackend, "is_available", staticmethod(lambda: True))
    with pytest.raises(FileNotFoundError, match="GGUF model file not found"):
        llama.generate(req)


def test_llama_cpp_generate_with_mocked_client(tmp_path: Path) -> None:
    """LlamaCppBackend normalizes output from an attached llama_cpp client."""
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"GGUF")
    backend = LlamaCppBackend(model_path=gguf_file)
    backend._client = lambda *_args, **_kwargs: {
        "choices": [{"text": "Ҷавоб"}],
        "usage": {"completion_tokens": 3},
    }

    response = backend.generate(
        InferenceRequest(
            model=str(gguf_file),
            prompt="Салом",
            backend=InferenceBackendKind.LLAMA_CPP,
        )
    )
    assert response.backend == InferenceBackendKind.LLAMA_CPP
    assert response.text == "Ҷавоб"
    assert response.tokens_generated == 3


def test_ollama_backend_list_and_generate(monkeypatch: pytest.MonkeyPatch) -> None:
    """OllamaBackend calls /api/tags and /api/generate via httpx."""
    request_obj = httpx.Request("GET", "http://127.0.0.1:11434/api/tags")
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:latest"}]},
            request=request_obj,
        ),
    )
    post_req = httpx.Request("POST", "http://127.0.0.1:11434/api/generate")
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *_args, **_kwargs: httpx.Response(
            200,
            json={"response": "Салом аз Ollama!", "eval_count": 7},
            request=post_req,
        ),
    )

    ollama = OllamaBackend(base_url="http://127.0.0.1:11434")
    assert ollama.list_models() == ["llama3.2:latest"]

    res = ollama.generate(InferenceRequest(model="llama3.2:latest", prompt="Салом"))
    assert res.backend == InferenceBackendKind.OLLAMA
    assert res.text == "Салом аз Ollama!"
    assert res.tokens_generated == 7


def test_evaluation_metrics() -> None:
    """Classification metrics, perplexity, and HF evaluate delegation work cleanly."""
    report = evaluate_classification(["pos", "neg", "pos", "neg"], ["pos", "neg", "neg", "neg"])
    assert report.num_samples == 4
    assert report.accuracy == pytest.approx(0.75)
    assert 0.0 <= report.f1_macro <= 1.0

    with pytest.raises(ValueError, match="equal length"):
        evaluate_classification(["a"], ["a", "b"])

    with pytest.raises(ValueError, match="empty"):
        evaluate_classification([], [])

    assert evaluate_perplexity_from_loss(0.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_perplexity_from_loss(-0.1)


def test_run_hf_metric_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_hf_metric calls evaluate.load with pinned revision."""

    class _FakeMetric:
        def compute(
            self, predictions: list[Any], references: list[Any], **_kw: Any
        ) -> dict[str, Any]:
            assert predictions == ["hi"]
            assert references == ["hi"]
            return {"exact_match": 1.0}

    monkeypatch.setattr("evaluate.load", lambda name, revision="main": _FakeMetric())
    out = run_hf_metric("exact_match", ["hi"], ["hi"])
    assert out == {"exact_match": 1.0}


@pytest.mark.asyncio
async def test_mcp_client_wrapper_and_langchain_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCPClientWrapper lists and calls tools through mocked MCP ClientSession."""

    class _FakeSession:
        def __init__(self, _r: Any, _w: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def initialize(self) -> None:
            return None

        async def list_tools(self) -> SimpleNamespace:
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="search_docs",
                        description="Search ModelForge docs",
                        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
                    )
                ]
            )

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> SimpleNamespace:
            return SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text=f"{name}:{arguments['q']}")],
            )

    @asynccontextmanager
    async def _fake_stdio_client(_params: Any) -> Any:
        yield (None, None)

    monkeypatch.setattr("modelforge.agents.mcp_client.stdio_client", _fake_stdio_client)
    monkeypatch.setattr("modelforge.agents.mcp_client.ClientSession", _FakeSession)

    wrapper = MCPClientWrapper(MCPServerConfig(command="python3", args=["-m", "demo"]))
    tools = await wrapper.list_tools()
    assert len(tools) == 1
    assert isinstance(tools[0], MCPToolInfo)
    assert tools[0].name == "search_docs"

    lc_specs = to_langchain_tool_specs(tools)
    assert lc_specs[0]["function"]["name"] == "search_docs"

    result = await wrapper.call_tool("search_docs", {"q": "unsloth"})
    assert result == {"tool": "search_docs", "is_error": False, "content": ["search_docs:unsloth"]}
