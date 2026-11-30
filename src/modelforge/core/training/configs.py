"""Pydantic configuration schemas for LLM fine-tuning."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class TrainerBackend(StrEnum):
    """Supported fine-tuning orchestration backends."""

    AUTO = "auto"
    UNSLOTH = "unsloth"
    HF = "hf"


class LoraConfigSpec(BaseModel):
    """LoRA adapter hyperparameters passed to PEFT / Unsloth."""

    r: int = Field(default=16, ge=1, le=512)
    lora_alpha: int = Field(default=16, ge=1, le=1024)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    use_gradient_checkpointing: str | bool = "unsloth"


class TrainingConfig(BaseModel):
    """Typed fine-tuning configuration for SFTTrainer."""

    model_name: str = Field(min_length=1, examples=["unsloth/tinyllama"])
    revision: str = Field(default="main", min_length=1)
    dataset_path: str = Field(min_length=1, examples=["./data/sample.jsonl"])
    output_dir: Path = Field(default=Path("./outputs"))
    backend: TrainerBackend = TrainerBackend.AUTO

    max_seq_length: int = Field(default=2048, ge=64, le=131072)
    load_in_4bit: bool = True
    load_in_8bit: bool = False

    num_train_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int = Field(default=-1, ge=-1)
    per_device_train_batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    warmup_steps: int = Field(default=5, ge=0)
    logging_steps: int = Field(default=1, ge=1)
    save_steps: int = Field(default=50, ge=1)
    seed: int = Field(default=42, ge=0)

    text_field: str = Field(default="text", min_length=1)
    packing: bool = False
    dry_run: bool = False
    lora: LoraConfigSpec = Field(default_factory=LoraConfigSpec)

    @model_validator(mode="after")
    def validate_quantization_flags(self) -> TrainingConfig:
        """Reject mutually exclusive 4-bit and 8-bit flags."""
        if self.load_in_4bit and self.load_in_8bit:
            raise ValueError("load_in_4bit and load_in_8bit cannot both be enabled.")
        return self


class TrainingResult(BaseModel):
    """Summary returned after a fine-tuning run."""

    backend_used: TrainerBackend
    model_name: str
    output_dir: Path
    train_loss: float | None = None
    global_step: int = 0
    dry_run: bool = False
