"""Synthetic checks for classification metrics."""

import numpy as np
import pytest

from cfip.evaluation.metrics import bootstrap_macro_f1_ci, classification_metrics


def test_metrics_match_known_confusion_matrix() -> None:
    """Compute expected macro-F1, accuracy, and class support."""
    y_true = ["neg"] * 10 + ["neu"] * 10 + ["pos"] * 10
    y_pred = (
        ["neg"] * 8 + ["neu"] * 2
        + ["neg"] + ["neu"] * 7 + ["pos"] * 2
        + ["neu"] + ["pos"] * 9
    )

    metrics = classification_metrics(
        y_true, y_pred, labels=["neg", "neu", "pos"], resamples=50, seed=7
    )

    expected_macro_f1 = ((16 / 19) + (14 / 20) + (18 / 21)) / 3
    assert metrics["confusion_matrix"].tolist() == [[8, 2, 0], [1, 7, 2], [0, 1, 9]]
    assert metrics["macro_f1"] == pytest.approx(expected_macro_f1)
    assert metrics["accuracy"] == pytest.approx(24 / 30)
    assert metrics["per_class"]["neg"]["support"] == 10


def test_bootstrap_ci_is_deterministic_for_seed() -> None:
    """Repeated count bootstraps with the same seed have identical limits."""
    matrix = np.array([[80, 20, 0], [10, 70, 20], [0, 10, 90]])

    first = bootstrap_macro_f1_ci(matrix, resamples=100, seed=91)
    second = bootstrap_macro_f1_ci(matrix, resamples=100, seed=91)

    assert first == second
