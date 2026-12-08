"""Synthetic checks for baseline eligibility and fitting."""

import pandas as pd
import pytest

from cfip.models.baseline import build_pipeline, eligible_rows, validate_eligible_rows


def test_baseline_pipeline_fits_and_predicts_on_tiny_data() -> None:
    """Fit the configured pipeline without reading real data or test rows."""
    frame = pd.DataFrame(
        [
            ("a", "amazon", "train", 1, "neg", "battery failed and screen cracked"),
            ("b", "amazon", "train", 2, "neg", "poor battery and broken screen"),
            ("c", "amazon", "train", 5, "pos", "excellent battery and bright screen"),
            ("d", "amazon", "train", 4, "pos", "great battery and clear screen"),
            ("e", "amazon", "train", 3, "neu", "battery and screen are average"),
            ("f", "amazon", "train", 3, "neu", "ordinary battery and screen"),
        ],
        columns=["review_id", "source", "split", "rating", "label", "text"],
    )
    config = {
        "seed": 3,
        "model": {
            "class_weight": "balanced",
            "tfidf": {
                "ngram_range": [1, 2],
                "min_df": 1,
                "sublinear_tf": True,
                "max_features": 100,
            },
            "logistic_regression": {"max_iter": 100},
        },
    }

    eligible = eligible_rows(frame, expected_split="train")
    model = build_pipeline(config, estimator_name="logistic_regression", c_value=1.0)
    model.fit(eligible["text"], eligible["label"])

    assert len(model.predict(eligible["text"])) == len(eligible)


def test_baseline_rejects_rows_outside_eligible_set() -> None:
    """Reject non-Amazon, unlabeled, or wrong-split model rows."""
    frame = pd.DataFrame(
        [
            {
                "source": "semeval",
                "split": "train",
                "rating": None,
                "label": None,
                "text": "sample",
            },
        ]
    )

    with pytest.raises(ValueError, match="outside eligible"):
        validate_eligible_rows(frame, expected_split="train")
