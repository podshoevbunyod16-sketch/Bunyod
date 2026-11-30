"""Model evaluation wrappers using Hugging Face Evaluate and scikit-learn."""

from modelforge.core.evaluation.evaluator import (
    ClassificationReport,
    evaluate_classification,
    evaluate_perplexity_from_loss,
    run_hf_metric,
)

__all__ = [
    "ClassificationReport",
    "evaluate_classification",
    "evaluate_perplexity_from_loss",
    "run_hf_metric",
]
