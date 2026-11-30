"""Integration tests for FastAPI training, models, datasets, and inference routes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modelforge.core.inference import InferenceBackendError, InferenceBackendKind, InferenceResponse


def test_training_jobs_crud_and_cancel(api_client: TestClient) -> None:
    """POST/GET/cancel training jobs work end-to-end against SQLite."""
    empty = api_client.get("/api/v1/training/jobs")
    assert empty.status_code == 200
    assert empty.json() == []

    create_resp = api_client.post(
        "/api/v1/training/jobs",
        json={
            "model_name": "unsloth/tinyllama",
            "dataset_source": "./data/sample.jsonl",
            "backend": "auto",
            "epochs": 2,
            "lora_rank": 8,
            "dry_run": False,
        },
    )
    assert create_resp.status_code == 201
    job = create_resp.json()
    assert job["status"] == "pending"
    assert job["model_name"] == "unsloth/tinyllama"
    job_id = job["id"]

    get_resp = api_client.get(f"/api/v1/training/jobs/{job_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == job_id

    cancel_resp = api_client.post(f"/api/v1/training/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "cancelled"

    dry_resp = api_client.post(
        "/api/v1/training/jobs",
        json={
            "model_name": "unsloth/tinyllama",
            "dataset_source": "./data/sample.jsonl",
            "dry_run": True,
        },
    )
    assert dry_resp.status_code == 201
    assert dry_resp.json()["status"] == "completed"

    missing = api_client.get("/api/v1/training/jobs/does_not_exist")
    assert missing.status_code == 404


def test_models_catalog_and_registration(api_client: TestClient) -> None:
    """Models route returns curated presets and newly registered records."""
    res = api_client.get("/api/v1/models")
    assert res.status_code == 200
    body = res.json()
    assert len(body["presets"]) >= 3
    assert body["registered"] == []

    reg = api_client.post(
        "/api/v1/models",
        json={
            "name": "tajik-gemma-lora",
            "base_model": "unsloth/gemma-2-2b-it-bnb-4bit",
            "artifact_path": "./outputs/tajik-gemma",
            "backend": "unsloth",
        },
    )
    assert reg.status_code == 201
    assert reg.json()["name"] == "tajik-gemma-lora"

    res2 = api_client.get("/api/v1/models")
    assert len(res2.json()["registered"]) == 1


def test_datasets_list_and_preview_endpoint(api_client: TestClient, tmp_path: Path) -> None:
    """Datasets preview route inspects local JSONL files and returns 404 when missing."""
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        json.dumps({"text": "Салом! Ин матни тоҷикӣ аст."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    resp = api_client.post(
        "/api/v1/datasets/preview",
        json={"source": str(sample), "sample_size": 3},
    )
    assert resp.status_code == 200
    preview = resp.json()
    assert preview["num_rows"] == 1
    assert "тоҷикӣ" in preview["sample_rows"][0]["text"]

    missing = api_client.post(
        "/api/v1/datasets/preview",
        json={"source": str(tmp_path / "nope.jsonl")},
    )
    assert missing.status_code == 404


def test_inference_endpoint_dispatch_and_errors(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inference route dispatches to backends and maps backend errors to HTTP 503."""
    monkeypatch.setattr(
        "modelforge.api.routes.inference.OllamaBackend.generate",
        lambda _self, req: InferenceResponse(
            backend=InferenceBackendKind.OLLAMA,
            model=req.model,
            text="Ҷавоби тестӣ",
            tokens_generated=4,
        ),
    )
    ok = api_client.post(
        "/api/v1/inference/generate",
        json={"model": "llama3.2", "prompt": "Салом", "backend": "ollama"},
    )
    assert ok.status_code == 200
    assert ok.json()["text"] == "Ҷавоби тестӣ"

    def _raise_unavailable(_self: object, _req: object) -> InferenceResponse:
        raise InferenceBackendError("Ollama daemon offline")

    monkeypatch.setattr(
        "modelforge.api.routes.inference.OllamaBackend.generate",
        _raise_unavailable,
    )
    err = api_client.post(
        "/api/v1/inference/generate",
        json={"model": "llama3.2", "prompt": "Салом", "backend": "ollama"},
    )
    assert err.status_code == 503
