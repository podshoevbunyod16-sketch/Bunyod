"""Dataset registry and preview endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from modelforge.api.deps import get_db_session
from modelforge.core.datasets import DatasetPreview, DatasetSpec, preview_dataset
from modelforge.db.models import DatasetRecord

router = APIRouter(prefix="/datasets", tags=["datasets"])


class DatasetPreviewRequest(BaseModel):
    """Request to load and preview a dataset using Hugging Face Datasets."""

    source: str = Field(min_length=1)
    split: str = Field(default="train", min_length=1)
    text_field: str = Field(default="text", min_length=1)
    sample_size: int = Field(default=5, ge=1, le=25)


@router.get("", response_model=list[DatasetRecord])
def list_datasets(
    session: Annotated[Session, Depends(get_db_session)],
) -> list[DatasetRecord]:
    """List registered datasets."""
    stmt = select(DatasetRecord).order_by(DatasetRecord.created_at.desc())  # type: ignore[attr-defined]
    return list(session.exec(stmt).all())


@router.post("/preview", response_model=DatasetPreview, status_code=status.HTTP_200_OK)
def preview_dataset_endpoint(payload: DatasetPreviewRequest) -> DatasetPreview:
    """Load a local or Hub dataset and return metadata + sample rows."""
    spec = DatasetSpec(
        source=payload.source,
        split=payload.split,
        text_field=payload.text_field,
        limit=payload.sample_size,
    )
    try:
        return preview_dataset(spec, sample_size=payload.sample_size)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
