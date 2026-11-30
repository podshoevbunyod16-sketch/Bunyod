"""Model catalog and artifact registration endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from modelforge.api.deps import get_db_session
from modelforge.db.models import ModelRecord

router = APIRouter(prefix="/models", tags=["models"])


class ModelPreset(BaseModel):
    """Curated Hugging Face / Unsloth model preset."""

    model_id: str
    family: str
    recommended_backend: str
    notes: str


class RegisterModelRequest(BaseModel):
    """Payload to register a fine-tuned or local model record."""

    name: str = Field(min_length=1, max_length=256)
    base_model: str = Field(min_length=1, max_length=512)
    artifact_path: str = Field(default="", max_length=1000)
    backend: str = Field(default="auto", max_length=64)


class ModelCatalogResponse(BaseModel):
    """Combined curated presets and registered model records."""

    presets: list[ModelPreset]
    registered: list[ModelRecord]


_CURATED_PRESETS: list[ModelPreset] = [
    ModelPreset(
        model_id="unsloth/tinyllama-bnb-4bit",
        family="Llama",
        recommended_backend="unsloth",
        notes="Fast 4-bit LoRA smoke & development preset (NVIDIA GPU).",
    ),
    ModelPreset(
        model_id="unsloth/gemma-2-2b-it-bnb-4bit",
        family="Gemma-2",
        recommended_backend="unsloth",
        notes="Compact multilingual 2B instruction model with QLoRA.",
    ),
    ModelPreset(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        family="Qwen2.5",
        recommended_backend="hf",
        notes="Multilingual CPU/GPU friendly baseline for Russian & Tajik SFT.",
    ),
]


@router.get("", response_model=ModelCatalogResponse)
def list_models(
    session: Annotated[Session, Depends(get_db_session)],
) -> ModelCatalogResponse:
    """Return curated model presets and registered local/fine-tuned models."""
    stmt = select(ModelRecord).order_by(ModelRecord.created_at.desc())  # type: ignore[attr-defined]
    registered = list(session.exec(stmt).all())
    return ModelCatalogResponse(presets=_CURATED_PRESETS, registered=registered)


@router.post("", response_model=ModelRecord, status_code=status.HTTP_201_CREATED)
def register_model(
    payload: RegisterModelRequest,
    session: Annotated[Session, Depends(get_db_session)],
) -> ModelRecord:
    """Register a model artifact in the database."""
    record = ModelRecord(
        name=payload.name,
        base_model=payload.base_model,
        artifact_path=payload.artifact_path,
        backend=payload.backend,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record
