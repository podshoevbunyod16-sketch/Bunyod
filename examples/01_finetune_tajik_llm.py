"""Example 01: Fine-tune a Tajik/multilingual LLM using Unsloth or HF fallback."""

from __future__ import annotations

import argparse
from pathlib import Path

from modelforge.core.datasets import DatasetSpec, preview_dataset
from modelforge.core.training import LoraConfigSpec, TrainingConfig, resolve_trainer
from modelforge.logging import configure_logging, get_logger


def main() -> None:
    """Preview Tajik JSONL dataset and validate/run LoRA fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune a Tajik LLM with ModelForge AI")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate config without GPU training"
    )
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).parent / "data" / "tajik_sample.jsonl"),
        help="Path to JSONL training dataset",
    )
    parser.add_argument(
        "--model",
        default="unsloth/tinyllama-bnb-4bit",
        help="Hugging Face or Unsloth model identifier",
    )
    args = parser.parse_args()

    configure_logging(log_level="INFO", json_logs=False)
    logger = get_logger("examples.finetune_tajik")

    preview = preview_dataset(DatasetSpec(source=args.dataset), sample_size=2)
    logger.info("dataset_ready", rows=preview.num_rows, columns=preview.columns)

    cfg = TrainingConfig(
        model_name=args.model,
        dataset_path=args.dataset,
        output_dir=Path("outputs/tajik-llm"),
        num_train_epochs=1.0,
        lora=LoraConfigSpec(r=16, lora_alpha=16),
        dry_run=args.dry_run,
    )
    trainer = resolve_trainer(cfg)
    result = trainer.train(cfg)
    logger.info(
        "training_finished",
        backend=result.backend_used.value,
        dry_run=result.dry_run,
        output_dir=str(result.output_dir),
    )


if __name__ == "__main__":
    main()
