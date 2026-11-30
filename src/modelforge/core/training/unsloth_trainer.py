"""Thin wrapper around Unsloth FastLanguageModel and TRL SFTTrainer."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

from trl.trainer.sft_config import SFTConfig

from modelforge.core.training.configs import (
    TrainerBackend,
    TrainingConfig,
    TrainingResult,
)
from modelforge.logging import get_logger

logger = get_logger("modelforge.training.unsloth")


class UnslothUnavailableError(RuntimeError):
    """Raised when Unsloth or CUDA GPU prerequisites are not available."""


class UnslothTrainer:
    """Orchestrates LoRA/QLoRA fine-tuning via Unsloth without custom ML code."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        logger.debug(
            "unsloth_trainer_initialized",
            model=config.model_name,
            max_seq_length=config.max_seq_length,
            load_in_4bit=config.load_in_4bit,
        )

    @staticmethod
    def is_available() -> tuple[bool, str]:
        """Check whether `unsloth` is installed and a CUDA GPU is accessible."""
        if importlib.util.find_spec("unsloth") is None:
            return False, "Package `unsloth` is not installed (install with `uv sync --extra gpu`)."
        if importlib.util.find_spec("torch") is None:
            return False, "PyTorch is not installed."
        torch_mod = importlib.import_module("torch")
        if not bool(torch_mod.cuda.is_available()):
            return False, "Unsloth requires an NVIDIA/supported CUDA GPU; none detected."
        return True, "ok"

    def build_model_kwargs(self) -> dict[str, Any]:
        """Return arguments for `FastLanguageModel.from_pretrained`."""
        return {
            "model_name": self.config.model_name,
            "max_seq_length": self.config.max_seq_length,
            "dtype": None,
            "load_in_4bit": self.config.load_in_4bit,
            "load_in_8bit": self.config.load_in_8bit,
        }

    def build_peft_kwargs(self) -> dict[str, Any]:
        """Return arguments for `FastLanguageModel.get_peft_model`."""
        lora = self.config.lora
        return {
            "r": lora.r,
            "target_modules": lora.target_modules,
            "lora_alpha": lora.lora_alpha,
            "lora_dropout": lora.lora_dropout,
            "bias": lora.bias,
            "use_gradient_checkpointing": lora.use_gradient_checkpointing,
            "random_state": self.config.seed,
        }

    def build_sft_config(self) -> SFTConfig:
        """Build a TRL `SFTConfig` for Unsloth training."""
        import torch

        has_cuda = bool(torch.cuda.is_available())
        use_bf16 = bool(has_cuda and torch.cuda.is_bf16_supported())
        return SFTConfig(
            output_dir=str(self.config.output_dir),
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            warmup_steps=self.config.warmup_steps,
            num_train_epochs=self.config.num_train_epochs,
            max_steps=self.config.max_steps,
            learning_rate=self.config.learning_rate,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            seed=self.config.seed,
            dataset_text_field=self.config.text_field,
            max_length=self.config.max_seq_length,
            packing=self.config.packing,
            bf16=use_bf16,
            fp16=bool(has_cuda and not use_bf16),
            use_cpu=not has_cuda,
            report_to="none",
        )

    def train(self, dataset: Any) -> TrainingResult:
        """Run fine-tuning via `unsloth.FastLanguageModel` and `trl.SFTTrainer`."""
        if self.config.dry_run:
            logger.info("unsloth_dry_run", model=self.config.model_name)
            return TrainingResult(
                backend_used=TrainerBackend.UNSLOTH,
                model_name=self.config.model_name,
                output_dir=self.config.output_dir,
                dry_run=True,
            )

        available, reason = self.is_available()
        if not available:
            raise UnslothUnavailableError(reason)

        # Unsloth must be imported prior to transformers/trl patching in live runs.
        unsloth_mod = importlib.import_module("unsloth")
        trl_mod = importlib.import_module("trl")
        fast_language_model = unsloth_mod.FastLanguageModel
        sft_trainer_cls = trl_mod.SFTTrainer

        model, tokenizer = fast_language_model.from_pretrained(**self.build_model_kwargs())
        model = fast_language_model.get_peft_model(model, **self.build_peft_kwargs())

        sft_config = self.build_sft_config()
        trainer = sft_trainer_cls(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            args=sft_config,
        )
        train_output = trainer.train()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(self.config.output_dir))
        tokenizer.save_pretrained(str(self.config.output_dir))

        return TrainingResult(
            backend_used=TrainerBackend.UNSLOTH,
            model_name=self.config.model_name,
            output_dir=self.config.output_dir,
            train_loss=float(train_output.training_loss),
            global_step=int(train_output.global_step),
            dry_run=False,
        )
