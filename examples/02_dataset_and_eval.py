"""Example 02: Load a UTF-8 dataset and compute scikit-learn classification & perplexity metrics."""

from __future__ import annotations

from pathlib import Path

from modelforge.core.datasets import DatasetSpec, preview_dataset
from modelforge.core.evaluation import evaluate_classification, evaluate_perplexity_from_loss
from modelforge.logging import configure_logging, get_logger


def main() -> None:
    """Run local dataset preview and evaluation metrics demo."""
    configure_logging(log_level="INFO", json_logs=False)
    logger = get_logger("examples.dataset_and_eval")

    sample_path = Path(__file__).parent / "data" / "tajik_sample.jsonl"
    preview = preview_dataset(DatasetSpec(source=str(sample_path)), sample_size=4)
    logger.info("preview_loaded", num_rows=preview.num_rows, first_row=preview.sample_rows[0])

    report = evaluate_classification(
        y_true=[1, 0, 1, 1, 0, 1],
        y_pred=[1, 0, 1, 0, 0, 1],
    )
    ppl = evaluate_perplexity_from_loss(0.42)
    logger.info(
        "evaluation_complete",
        accuracy=round(report.accuracy, 4),
        f1_macro=round(report.f1_macro, 4),
        perplexity=round(ppl, 4),
    )


if __name__ == "__main__":
    main()
