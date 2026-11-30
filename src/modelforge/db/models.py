"""SQLModel database entities for ModelForge AI."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from sqlmodel import Field, SQLModel


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return uuid4().hex[:12]


class JobStatus(StrEnum):
    """Lifecycle states for training jobs."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Project(SQLModel, table=True):
    """Workspace project grouping models, datasets, and training runs."""

    __tablename__ = "projects"

    id: str = Field(default_factory=_new_id, primary_key=True, max_length=64)
    name: str = Field(index=True, max_length=200)
    description: str = Field(default="", max_length=2000)
    created_at: datetime = Field(default_factory=_utc_now)


class DatasetRecord(SQLModel, table=True):
    """Registered dataset metadata."""

    __tablename__ = "dataset_records"

    id: str = Field(default_factory=_new_id, primary_key=True, max_length=64)
    project_id: str | None = Field(default=None, foreign_key="projects.id", index=True)
    name: str = Field(index=True, max_length=200)
    source: str = Field(max_length=1000)
    split: str = Field(default="train", max_length=64)
    num_rows: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=_utc_now)


class ModelRecord(SQLModel, table=True):
    """Registered base or fine-tuned model artifact."""

    __tablename__ = "model_records"

    id: str = Field(default_factory=_new_id, primary_key=True, max_length=64)
    project_id: str | None = Field(default=None, foreign_key="projects.id", index=True)
    name: str = Field(index=True, max_length=256)
    base_model: str = Field(max_length=512)
    artifact_path: str = Field(default="", max_length=1000)
    backend: str = Field(default="auto", max_length=64)
    created_at: datetime = Field(default_factory=_utc_now)


class TrainingJob(SQLModel, table=True):
    """Tracked fine-tuning execution record."""

    __tablename__ = "training_jobs"

    id: str = Field(default_factory=_new_id, primary_key=True, max_length=64)
    project_id: str | None = Field(default=None, foreign_key="projects.id", index=True)
    model_name: str = Field(index=True, max_length=512)
    dataset_source: str = Field(max_length=1000)
    backend: str = Field(default="auto", max_length=64)
    status: str = Field(default=JobStatus.PENDING.value, index=True, max_length=32)
    epochs: float = Field(default=1.0, gt=0.0)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    lora_rank: int = Field(default=16, ge=1)
    output_dir: str = Field(default="./outputs", max_length=1000)
    train_loss: float | None = Field(default=None)
    error_message: str | None = Field(default=None, max_length=4000)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
