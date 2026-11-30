"""Hugging Face Datasets loader and preview utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from datasets import Dataset, load_dataset
from pydantic import BaseModel, Field

from modelforge.logging import get_logger

logger = get_logger("modelforge.datasets.loader")

_EXTENSION_BUILDERS: dict[str, str] = {
    ".jsonl": "json",
    ".json": "json",
    ".parquet": "parquet",
    ".csv": "csv",
    ".txt": "text",
}


class DatasetSpec(BaseModel):
    """Specification for loading a dataset from disk or Hugging Face Hub."""

    source: str = Field(min_length=1, examples=["./data/sample.jsonl"])
    split: str = Field(default="train", min_length=1)
    revision: str = Field(default="main", min_length=1)
    text_field: str = Field(default="text", min_length=1)
    prompt_field: str | None = None
    completion_field: str | None = None
    limit: int | None = Field(default=None, ge=1)


class DatasetPreview(BaseModel):
    """Metadata and sample rows for a loaded dataset."""

    source: str
    split: str
    num_rows: int
    columns: list[str]
    sample_rows: list[dict[str, Any]]


def _is_local_file_reference(source: str) -> bool:
    path = Path(source)
    return (
        path.exists()
        or source.startswith(("./", "../", "/"))
        or path.suffix.lower() in _EXTENSION_BUILDERS
    )


def load_hf_dataset(spec: DatasetSpec) -> Dataset:
    """Load a Hugging Face `Dataset` from a local file or Hub repository."""
    if _is_local_file_reference(spec.source):
        path = Path(spec.source)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {spec.source}")
        builder = _EXTENSION_BUILDERS.get(path.suffix.lower())
        if builder is None:
            supported = ", ".join(sorted(_EXTENSION_BUILDERS))
            raise ValueError(
                f"Unsupported local dataset extension '{path.suffix}'. Supported: {supported}"
            )
        dataset = cast(
            Dataset,
            load_dataset(builder, data_files=str(path), split=spec.split, revision=spec.revision),
        )
    else:
        dataset = cast(
            Dataset,
            load_dataset(spec.source, split=spec.split, revision=spec.revision),
        )

    if spec.limit is not None and len(dataset) > spec.limit:
        dataset = dataset.select(range(spec.limit))

    columns = list(dataset.column_names)
    if (
        spec.text_field not in columns
        and spec.prompt_field is not None
        and spec.completion_field is not None
        and spec.prompt_field in columns
        and spec.completion_field in columns
    ):
        prompt_col = spec.prompt_field
        completion_col = spec.completion_field
        target_col = spec.text_field

        def _combine_prompt_completion(row: dict[str, Any]) -> dict[str, Any]:
            prompt_text = str(row[prompt_col]).strip()
            completion_text = str(row[completion_col]).strip()
            return {
                target_col: f"### Instruction:\n{prompt_text}\n\n### Response:\n{completion_text}"
            }

        dataset = dataset.map(_combine_prompt_completion)

    logger.info(
        "dataset_loaded",
        source=spec.source,
        split=spec.split,
        num_rows=len(dataset),
        columns=list(dataset.column_names),
    )
    return dataset


def preview_dataset(spec: DatasetSpec, sample_size: int = 5) -> DatasetPreview:
    """Load a dataset and return summary metadata plus up to `sample_size` rows."""
    dataset = load_hf_dataset(spec)
    count = min(max(sample_size, 0), len(dataset))
    samples = [dict(dataset[idx]) for idx in range(count)]
    return DatasetPreview(
        source=spec.source,
        split=spec.split,
        num_rows=len(dataset),
        columns=list(dataset.column_names),
        sample_rows=samples,
    )
