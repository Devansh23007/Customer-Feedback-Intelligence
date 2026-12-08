"""Synthetic tests for gold subset sampling and evaluation readiness."""

import pandas as pd

from cfip.evaluation.gold import evaluate_gold_file, sample_gold_reviews


def test_gold_sampler_is_balanced_reproducible_and_test_only() -> None:
    """Sample 100 per rating-derived class deterministically from TEST rows."""
    rows = []
    for label, rating in (("neg", 1), ("neu", 3), ("pos", 5)):
        for index in range(105):
            rows.append(
                {
                    "review_id": f"{label}-{index}",
                    "source": "amazon",
                    "split": "test",
                    "rating": rating,
                    "label": label,
                    "text": f"Synthetic {label} review {index}",
                }
            )
    test = pd.DataFrame(rows)

    first = sample_gold_reviews(test, per_class=100, seed=12)
    second = sample_gold_reviews(test, per_class=100, seed=12)

    pd.testing.assert_frame_equal(first, second)
    assert first["derived_label"].value_counts().to_dict() == {"neg": 100, "neu": 100, "pos": 100}
    assert first["human_label"].eq("").all()
    assert set(first["review_id"]).issubset(set(test["review_id"]))


def test_gold_sampler_rejects_non_test_rows() -> None:
    """Prevent training or validation records entering the annotation subset."""
    test = pd.DataFrame(
        [
            {
                "review_id": "r1",
                "source": "amazon",
                "split": "train",
                "rating": 5,
                "label": "pos",
                "text": "synthetic",
            }
        ]
    )

    try:
        sample_gold_reviews(test, per_class=1, seed=12)
    except ValueError as error:
        assert "TEST rows only" in str(error)
    else:
        raise AssertionError("non-test input was accepted")


def test_gold_evaluation_returns_cleanly_when_human_labels_are_incomplete(tmp_path) -> None:
    """Treat blank human labels as an incomplete annotation file, not a crash."""
    path = tmp_path / "gold.csv"
    pd.DataFrame(
        [{"review_id": "r1", "text": "sample", "derived_label": "pos", "human_label": ""}]
    ).to_csv(path, index=False)

    assert evaluate_gold_file(path, seed=5) is None
