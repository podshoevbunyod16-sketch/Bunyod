"""Smoke and unit tests for Hugging Face Datasets loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modelforge.core.datasets import DatasetSpec, load_hf_dataset, preview_dataset


def test_load_local_jsonl_tajik_dataset(tmp_path: Path) -> None:
    """Local JSONL datasets with Tajik/Russian UTF-8 text load cleanly via HF datasets."""
    data_file = tmp_path / "tajik.jsonl"
    rows = [
        {"text": "Салом ҷаҳон! Забони тоҷикӣ."},
        {"text": "Ҳарфҳои хоси тоҷикӣ: ғ, ӣ, қ, ӯ, ҳ, ҷ."},
        {"text": "Моделсозӣ бо ModelForge AI."},
    ]
    data_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    spec = DatasetSpec(source=str(data_file), limit=2)
    dataset = load_hf_dataset(spec)
    assert len(dataset) == 2
    assert dataset.column_names == ["text"]
    assert "ҷаҳон" in dataset[0]["text"]
    assert "ғ, ӣ, қ, ӯ, ҳ, ҷ" in dataset[1]["text"]


def test_load_prompt_completion_formats_text_field(tmp_path: Path) -> None:
    """Dataset loader formats prompt + completion columns into the target text column."""
    data_file = tmp_path / "pairs.json"
    rows = [
        {"instruction": "Тарҷума кун", "output": "Салом!"},
        {"instruction": "Пойтахти Тоҷикистон?", "output": "Душанбе"},
    ]
    data_file.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    spec = DatasetSpec(
        source=str(data_file),
        text_field="text",
        prompt_field="instruction",
        completion_field="output",
    )
    preview = preview_dataset(spec, sample_size=1)
    assert preview.num_rows == 2
    assert "text" in preview.columns
    assert len(preview.sample_rows) == 1
    assert "### Instruction:\nТарҷума кун" in preview.sample_rows[0]["text"]
    assert "### Response:\nСалом!" in preview.sample_rows[0]["text"]


def test_missing_or_unsupported_dataset_raises(tmp_path: Path) -> None:
    """Missing local paths and unsupported formats fail with clear exceptions."""
    with pytest.raises(FileNotFoundError):
        load_hf_dataset(DatasetSpec(source=str(tmp_path / "missing.jsonl")))

    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK")
    with pytest.raises(ValueError, match="Unsupported local dataset extension"):
        load_hf_dataset(DatasetSpec(source=str(bad_file)))
