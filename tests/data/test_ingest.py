"""Synthetic-record tests for labels and canonical ingestion schema."""

import math

import pandas as pd
import pytest

from cfip.data.ingest import (
    CANONICAL_COLUMNS,
    _amazon_record,
    map_rating_to_label,
    validate_records,
)


@pytest.mark.parametrize(
    ("rating", "expected"),
    [
        (1, "neg"),
        (2, "neg"),
        (3, "neu"),
        (4, "pos"),
        (5, "pos"),
        (1.5, "neg"),
        (4.5, "pos"),
        (None, None),
        (float("nan"), None),
        (0, None),
        (6, None),
        ("invalid", None),
    ],
)
def test_rating_mapping_edges(rating: object, expected: str | None) -> None:
    """Rating mapping handles valid, missing, and out-of-range values."""
    actual = map_rating_to_label(rating)
    assert actual == expected
    if isinstance(rating, float) and math.isnan(rating):
        assert actual is None


def test_amazon_row_uses_parent_asin_and_canonical_schema() -> None:
    """Amazon mapping uses parent_asin as product_id and validates all fields."""
    record = _amazon_record(
        "Electronics",
        {
            "parent_asin": "PARENT-1",
            "review_id": "review-1",
            "text": "A synthetic review for schema validation.",
            "rating": 5,
            "timestamp": 1_700_000_000_000,
        },
    )
    frame = validate_records([record])
    assert frame.columns.tolist() == CANONICAL_COLUMNS
    assert frame.loc[0, "product_id"] == "PARENT-1"
    assert frame.loc[0, "source"] == "amazon"
    assert frame.loc[0, "label"] == "pos"
    assert frame.loc[0, "split"] == "unassigned"
    assert pd.notna(frame.loc[0, "timestamp"])


def test_schema_validation_rejects_missing_required_fields() -> None:
    """Malformed synthetic records fail canonical schema validation."""
    with pytest.raises(ValueError):
        validate_records([{"review_id": "missing-fields"}])
