"""Synthetic checks for label audit validation."""

import pandas as pd
import pytest

from scripts.label_audit import audit_frames, validate_rating_labels


def test_audit_reports_null_share_and_label_distribution() -> None:
    """Report source/split counts and null-label share."""
    frame = pd.DataFrame(
        {
            "source": ["amazon", "amazon", "semeval", "twitter"],
            "split": ["train", "train", "train", "test"],
            "rating": [1, 5, None, None],
            "label": ["neg", "pos", None, None],
        }
    )

    report = audit_frames({"train": frame})

    amazon = report.loc[report["source"].eq("amazon")].iloc[0]
    semeval = report.loc[report["source"].eq("semeval")].iloc[0]
    assert amazon["rows"] == 2
    assert amazon["null_label_share"] == 0
    assert amazon["neg"] == 1
    assert amazon["pos"] == 1
    assert semeval["null_label_share"] == 1


def test_audit_rejects_non_amazon_labels_or_wrong_rating_mapping() -> None:
    """Stop audit when a source's labels violate the approved eligibility."""
    wrong = pd.DataFrame(
        {"source": ["amazon"], "rating": [1], "label": ["pos"]}
    )
    with pytest.raises(ValueError, match="do not match"):
        validate_rating_labels(wrong)

    other = pd.DataFrame(
        {"source": ["twitter"], "rating": [None], "label": ["neg"]}
    )
    with pytest.raises(ValueError, match="Non-Amazon"):
        validate_rating_labels(other)
