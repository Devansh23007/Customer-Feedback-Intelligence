"""Classification metrics and fast count-based bootstrap confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def _macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Calculate macro-F1 for one or many confusion matrices."""
    true_positive = np.diagonal(counts, axis1=-2, axis2=-1)
    predicted = counts.sum(axis=-2)
    actual = counts.sum(axis=-1)
    denominator = predicted + actual
    per_class = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive, dtype=float),
        where=denominator != 0,
    )
    return np.asarray(per_class.mean(axis=-1), dtype=float)


def bootstrap_macro_f1_ci(
    matrix: np.ndarray,
    *,
    resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Estimate a percentile CI by resampling confusion-matrix cell counts."""
    if resamples < 1 or not 0 < confidence_level < 1:
        raise ValueError("resamples must be positive and confidence_level must be between 0 and 1")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.sum() < 1:
        raise ValueError("matrix must be a non-empty square confusion matrix")
    rng = np.random.default_rng(seed)
    probabilities = matrix.ravel() / matrix.sum()
    samples = rng.multinomial(int(matrix.sum()), probabilities, size=resamples)
    sampled_matrices = samples.reshape(resamples, *matrix.shape)
    scores = _macro_f1_from_counts(sampled_matrices)
    alpha = (1.0 - confidence_level) / 2
    lower, upper = np.quantile(scores, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def classification_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    labels: list[str],
    resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Return accuracy, macro/per-class F1, confusion matrix, report and CI."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    ci = bootstrap_macro_f1_ci(
        matrix,
        resamples=resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1_ci_lower": ci[0],
        "macro_f1_ci_upper": ci[1],
        "per_class": {label: report[label] for label in labels},
        "confusion_matrix": matrix,
        "classification_report": report,
    }
