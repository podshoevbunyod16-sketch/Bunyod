"""Evaluation metrics built on Hugging Face `evaluate` and `scikit-learn`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import evaluate
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from modelforge.logging import get_logger

logger = get_logger("modelforge.evaluation")


class ClassificationReport(BaseModel):
    """Standard classification metrics computed by scikit-learn."""

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    num_samples: int


def evaluate_classification(
    y_true: Sequence[str | int],
    y_pred: Sequence[str | int],
) -> ClassificationReport:
    """Compute accuracy, precision, recall, and macro-F1 via scikit-learn."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    if not y_true:
        raise ValueError("Cannot evaluate empty prediction sequences.")

    report = ClassificationReport(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_macro=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        recall_macro=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        num_samples=len(y_true),
    )
    logger.info("classification_evaluated", accuracy=report.accuracy, f1=report.f1_macro)
    return report


def evaluate_perplexity_from_loss(average_loss: float) -> float:
    """Compute perplexity `exp(loss)` with overflow guard."""
    if average_loss < 0:
        raise ValueError("average_loss must be non-negative.")
    return float(math.exp(min(average_loss, 50.0)))


def run_hf_metric(
    metric_name: str,
    predictions: Sequence[Any],
    references: Sequence[Any],
    revision: str = "main",
    **compute_kwargs: Any,
) -> dict[str, Any]:
    """Load and compute a metric via Hugging Face `evaluate`."""
    metric = evaluate.load(metric_name, revision=revision)
    result = metric.compute(
        predictions=list(predictions), references=list(references), **compute_kwargs
    )
    return dict(result) if result is not None else {}
