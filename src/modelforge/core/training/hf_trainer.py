"""Standard Hugging Face Transformers + PEFT + TRL SFTTrainer wrapper."""

from __future__ import annotations

from typing import Any

from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

from modelforge.core.training.configs import (
    TrainerBackend,
    TrainingConfig,
    TrainingResult,
)
from modelforge.core.training.unsloth_trainer import UnslothTrainer
from modelforge.logging import get_logger

logger = get_logger("modelforge.training.hf")


class HFTrainer:
    """CPU/GPU-compatible fine-tuning wrapper using HF Transformers + PEFT + TRL."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        logger.debug("hf_trainer_initialized", model=config.model_name)

    def build_lora_config(self) -> LoraConfig:
        """Create a PEFT `LoraConfig` for causal language modeling."""
        lora = self.config.lora
        return LoraConfig(
            r=lora.r,
            lora_alpha=lora.lora_alpha,
            lora_dropout=lora.lora_dropout,
            bias=lora.bias,
            target_modules=lora.target_modules,
            task_type=TaskType.CAUSAL_LM,
        )

    def build_sft_config(self) -> SFTConfig:
        """Build a TRL `SFTConfig`."""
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
        """Run fine-tuning via `transformers`, `peft`, and `trl.SFTTrainer`."""
        if self.config.dry_run:
            logger.info("hf_dry_run", model=self.config.model_name)
            return TrainingResult(
                backend_used=TrainerBackend.HF,
                model_name=self.config.model_name,
                output_dir=self.config.output_dir,
                dry_run=True,
            )

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            revision=self.config.revision,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            revision=self.config.revision,
        )
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            args=self.build_sft_config(),
            peft_config=self.build_lora_config(),
        )
        train_output = trainer.train()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(self.config.output_dir))

        return TrainingResult(
            backend_used=TrainerBackend.HF,
            model_name=self.config.model_name,
            output_dir=self.config.output_dir,
            train_loss=float(train_output.training_loss),
            global_step=int(train_output.global_step),
            dry_run=False,
        )


def resolve_trainer(config: TrainingConfig) -> UnslothTrainer | HFTrainer:
    """Select the appropriate trainer backend for the current runtime."""
    if config.backend == TrainerBackend.UNSLOTH:
        return UnslothTrainer(config)
    if config.backend == TrainerBackend.HF:
        return HFTrainer(config)

    available, _reason = UnslothTrainer.is_available()
    if available:
        return UnslothTrainer(config)
    return HFTrainer(config)
