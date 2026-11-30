"""Initial database schema for projects, datasets, models, and training jobs.

Revision ID: 0001_initial
Revises:
Create Date: 2026-11-30
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create initial ModelForge AI tables."""
    op.create_table(
        "projects",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.String(length=2000), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_projects_name", "projects", ["name"], unique=False)

    op.create_table(
        "dataset_records",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("source", sa.String(length=1000), nullable=False),
        sa.Column("split", sa.String(length=64), nullable=False),
        sa.Column("num_rows", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_dataset_records_name", "dataset_records", ["name"], unique=False)
    op.create_index(
        "ix_dataset_records_project_id", "dataset_records", ["project_id"], unique=False
    )

    op.create_table(
        "model_records",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("base_model", sa.String(length=512), nullable=False),
        sa.Column("artifact_path", sa.String(length=1000), nullable=False),
        sa.Column("backend", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_records_name", "model_records", ["name"], unique=False)
    op.create_index("ix_model_records_project_id", "model_records", ["project_id"], unique=False)

    op.create_table(
        "training_jobs",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("model_name", sa.String(length=512), nullable=False),
        sa.Column("dataset_source", sa.String(length=1000), nullable=False),
        sa.Column("backend", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("epochs", sa.Float(), nullable=False),
        sa.Column("learning_rate", sa.Float(), nullable=False),
        sa.Column("lora_rank", sa.Integer(), nullable=False),
        sa.Column("output_dir", sa.String(length=1000), nullable=False),
        sa.Column("train_loss", sa.Float(), nullable=True),
        sa.Column("error_message", sa.String(length=4000), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_training_jobs_model_name", "training_jobs", ["model_name"], unique=False)
    op.create_index("ix_training_jobs_project_id", "training_jobs", ["project_id"], unique=False)
    op.create_index("ix_training_jobs_status", "training_jobs", ["status"], unique=False)


def downgrade() -> None:
    """Drop initial ModelForge AI tables."""
    op.drop_index("ix_training_jobs_status", table_name="training_jobs")
    op.drop_index("ix_training_jobs_project_id", table_name="training_jobs")
    op.drop_index("ix_training_jobs_model_name", table_name="training_jobs")
    op.drop_table("training_jobs")

    op.drop_index("ix_model_records_project_id", table_name="model_records")
    op.drop_index("ix_model_records_name", table_name="model_records")
    op.drop_table("model_records")

    op.drop_index("ix_dataset_records_project_id", table_name="dataset_records")
    op.drop_index("ix_dataset_records_name", table_name="dataset_records")
    op.drop_table("dataset_records")

    op.drop_index("ix_projects_name", table_name="projects")
    op.drop_table("projects")
