"""Training job management endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from modelforge.api.deps import get_db_session
from modelforge.core.training import LoraConfigSpec, TrainerBackend, TrainingConfig, resolve_trainer
from modelforge.db.models import JobStatus, TrainingJob

router = APIRouter(prefix="/training", tags=["training"])


class CreateTrainingJobRequest(BaseModel):
    """Payload to create and validate a fine-tuning job."""

    model_name: str = Field(min_length=1, examples=["unsloth/tinyllama"])
    dataset_source: str = Field(min_length=1, examples=["./data/sample.jsonl"])
    backend: TrainerBackend = TrainerBackend.AUTO
    epochs: float = Field(default=1.0, gt=0.0, le=100.0)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1.0)
    lora_rank: int = Field(default=16, ge=1, le=256)
    max_seq_length: int = Field(default=2048, ge=64, le=131072)
    output_dir: str = Field(default="./outputs", min_length=1)
    dry_run: bool = False


@router.get("/jobs", response_model=list[TrainingJob])
def list_training_jobs(
    session: Annotated[Session, Depends(get_db_session)],
) -> list[TrainingJob]:
    """List training jobs ordered newest first."""
    stmt = select(TrainingJob).order_by(TrainingJob.created_at.desc())  # type: ignore[attr-defined]
    return list(session.exec(stmt).all())


@router.post("/jobs", response_model=TrainingJob, status_code=status.HTTP_201_CREATED)
def create_training_job(
    payload: CreateTrainingJobRequest,
    session: Annotated[Session, Depends(get_db_session)],
) -> TrainingJob:
    """Create a training job and validate its configuration."""
    cfg = TrainingConfig(
        model_name=payload.model_name,
        dataset_path=payload.dataset_source,
        output_dir=Path(payload.output_dir),
        backend=payload.backend,
        num_train_epochs=payload.epochs,
        learning_rate=payload.learning_rate,
        max_seq_length=payload.max_seq_length,
        dry_run=payload.dry_run,
        lora=LoraConfigSpec(r=payload.lora_rank, lora_alpha=payload.lora_rank),
    )

    initial_status = JobStatus.PENDING.value
    if payload.dry_run:
        trainer = resolve_trainer(cfg)
        trainer.train(dataset=None)
        initial_status = JobStatus.COMPLETED.value

    job = TrainingJob(
        model_name=cfg.model_name,
        dataset_source=cfg.dataset_path,
        backend=cfg.backend.value,
        status=initial_status,
        epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        lora_rank=cfg.lora.r,
        output_dir=str(cfg.output_dir),
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


@router.get("/jobs/{job_id}", response_model=TrainingJob)
def get_training_job(
    job_id: str,
    session: Annotated[Session, Depends(get_db_session)],
) -> TrainingJob:
    """Retrieve a single training job by ID."""
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
    return job


@router.post("/jobs/{job_id}/cancel", response_model=TrainingJob)
def cancel_training_job(
    job_id: str,
    session: Annotated[Session, Depends(get_db_session)],
) -> TrainingJob:
    """Cancel a pending or running training job."""
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job '{job_id}' not found.")
    if job.status in {JobStatus.PENDING.value, JobStatus.RUNNING.value}:
        job.status = JobStatus.CANCELLED.value
        job.updated_at = datetime.now(UTC)
        session.add(job)
        session.commit()
        session.refresh(job)
    return job
