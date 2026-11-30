"""Smoke and unit tests for Unsloth and HF training wrappers."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from modelforge.core.training import (
    HFTrainer,
    LoraConfigSpec,
    TrainerBackend,
    TrainingConfig,
    UnslothTrainer,
    UnslothUnavailableError,
    resolve_trainer,
)


def test_training_config_rejects_both_4bit_and_8bit() -> None:
    """TrainingConfig rejects mutually exclusive 4-bit and 8-bit options."""
    with pytest.raises(ValidationError, match="cannot both be enabled"):
        TrainingConfig(
            model_name="unsloth/tinyllama",
            dataset_path="./data/sample.jsonl",
            load_in_4bit=True,
            load_in_8bit=True,
        )


@pytest.mark.parametrize(
    "model_id",
    [
        "unsloth/tinyllama",
        "hf-internal-testing/tiny-random-LlamaForCausalLM",
    ],
)
def test_unsloth_trainer_init_cpu_smoke(tmp_path: Path, model_id: str) -> None:
    """UnslothTrainer initializes cleanly on CPU and builds valid TRL SFTConfig."""
    config = TrainingConfig(
        model_name=model_id,
        dataset_path="./data/sample.jsonl",
        output_dir=tmp_path / "out",
        max_seq_length=512,
        num_train_epochs=1,
        dry_run=True,
        lora=LoraConfigSpec(r=8, lora_alpha=16),
    )
    trainer = UnslothTrainer(config)

    model_kwargs = trainer.build_model_kwargs()
    peft_kwargs = trainer.build_peft_kwargs()
    sft_config = trainer.build_sft_config()

    assert model_kwargs["model_name"] == model_id
    assert model_kwargs["max_seq_length"] == 512
    assert peft_kwargs["r"] == 8
    assert peft_kwargs["lora_alpha"] == 16
    assert sft_config.output_dir == str(tmp_path / "out")
    assert sft_config.max_length == 512

    result = trainer.train(dataset=None)
    assert result.dry_run is True
    assert result.backend_used == TrainerBackend.UNSLOTH


def test_unsloth_unavailable_raises_clean_error_on_cpu(tmp_path: Path) -> None:
    """Non-dry-run training raises UnslothUnavailableError when GPU/unsloth is absent."""
    available, reason = UnslothTrainer.is_available()
    assert available is False
    assert "unsloth" in reason.lower() or "gpu" in reason.lower()

    config = TrainingConfig(
        model_name="hf-internal-testing/tiny-random-LlamaForCausalLM",
        dataset_path="./data/sample.jsonl",
        output_dir=tmp_path / "out",
        backend=TrainerBackend.UNSLOTH,
        dry_run=False,
    )
    trainer = UnslothTrainer(config)
    with pytest.raises(UnslothUnavailableError):
        trainer.train(dataset=None)


def test_hf_trainer_config_and_auto_resolution(tmp_path: Path) -> None:
    """HFTrainer builds PEFT LoraConfig and AUTO backend falls back to HFTrainer on CPU."""
    config = TrainingConfig(
        model_name="hf-internal-testing/tiny-random-LlamaForCausalLM",
        dataset_path="./data/sample.jsonl",
        output_dir=tmp_path / "hf_out",
        backend=TrainerBackend.AUTO,
        dry_run=True,
    )
    resolved = resolve_trainer(config)
    assert isinstance(resolved, HFTrainer)

    lora_cfg = resolved.build_lora_config()
    sft_cfg = resolved.build_sft_config()
    assert lora_cfg.r == 16
    assert sft_cfg.output_dir == str(tmp_path / "hf_out")

    res = resolved.train(dataset=None)
    assert res.dry_run is True
    assert res.backend_used == TrainerBackend.HF
