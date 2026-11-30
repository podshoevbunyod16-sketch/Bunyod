"""Integration tests for SQLModel database and Alembic migrations."""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlmodel import Session, select

from modelforge.db import (
    DatasetRecord,
    JobStatus,
    ModelRecord,
    Project,
    TrainingJob,
    get_engine,
    init_db,
)
from modelforge.db.session import clear_engine_cache


def test_alembic_upgrade_and_downgrade_cycle(tmp_path: Path) -> None:
    """Alembic migrations cleanly apply and revert all core tables."""
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file}"

    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    engine = get_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"projects", "dataset_records", "model_records", "training_jobs"}.issubset(tables)

    command.downgrade(cfg, "base")
    tables_after_downgrade = set(inspect(engine).get_table_names())
    assert "training_jobs" not in tables_after_downgrade

    command.upgrade(cfg, "head")
    clear_engine_cache()


def test_sqlmodel_crud_persistence(tmp_path: Path) -> None:
    """Projects, datasets, models, and training jobs persist via SQLModel."""
    db_url = f"sqlite:///{tmp_path / 'crud.db'}"
    init_db(db_url)
    engine = get_engine(db_url)

    with Session(engine) as session:
        project = Project(name="Tajik LLM Lab", description="Fine-tuning experiment")
        session.add(project)
        session.commit()
        session.refresh(project)

        dataset = DatasetRecord(
            project_id=project.id,
            name="tajik-corpus",
            source="./data/tajik.jsonl",
            num_rows=100,
        )
        model = ModelRecord(
            project_id=project.id,
            name="tajik-tinyllama-lora",
            base_model="unsloth/tinyllama",
            backend="unsloth",
        )
        job = TrainingJob(
            project_id=project.id,
            model_name="unsloth/tinyllama",
            dataset_source="./data/tajik.jsonl",
            backend="hf",
            status=JobStatus.COMPLETED.value,
            train_loss=1.25,
        )
        session.add(dataset)
        session.add(model)
        session.add(job)
        session.commit()

        jobs = session.exec(select(TrainingJob).where(TrainingJob.project_id == project.id)).all()
        assert len(jobs) == 1
        assert jobs[0].status == "completed"
        assert jobs[0].train_loss == 1.25

    clear_engine_cache()
