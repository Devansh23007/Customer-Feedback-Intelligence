"""Synthetic-data tests for deterministic product-group splitting."""

import pandas as pd

from cfip.data.split import split_dataframe


def _synthetic_reviews() -> pd.DataFrame:
    """Build balanced synthetic reviews with multiple rows per product."""
    records = []
    labels = ("neg", "neu", "pos")
    for product_number in range(60):
        for review_number in range(2):
            records.append(
                {
                    "review_id": f"r-{product_number:03}-{review_number}",
                    "product_id": f"p-{product_number:03}",
                    "label": labels[product_number % len(labels)],
                    "text": f"Synthetic review {product_number} {review_number}",
                }
            )
    return pd.DataFrame(records)


def _split(frame: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, str]:
    """Apply the shared fixed-ratio split settings to synthetic reviews."""
    return split_dataframe(
        frame,
        seed=23,
        candidate_count=20,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
    )


def test_no_product_id_crosses_splits_and_ratios_are_close() -> None:
    """Product groups stay intact and row shares approximate 80/10/10."""
    frame = _synthetic_reviews()
    partitions, _manifest, _content_hash = _split(frame)
    product_groups = {name: set(partition["product_id"]) for name, partition in partitions.items()}
    assert product_groups["train"].isdisjoint(product_groups["val"])
    assert product_groups["train"].isdisjoint(product_groups["test"])
    assert product_groups["val"].isdisjoint(product_groups["test"])
    shares = {name: len(partition) / len(frame) for name, partition in partitions.items()}
    assert abs(shares["train"] - 0.8) <= 0.04
    assert abs(shares["val"] - 0.1) <= 0.04
    assert abs(shares["test"] - 0.1) <= 0.04


def test_same_seed_produces_identical_manifest_and_hash() -> None:
    """The same input and seed produce a stable manifest and content hash."""
    frame = _synthetic_reviews()
    _first_parts, first_manifest, first_hash = _split(frame)
    _second_parts, second_manifest, second_hash = _split(frame)
    pd.testing.assert_frame_equal(first_manifest, second_manifest)
    assert first_hash == second_hash
    assert len(first_hash) == 64


def test_preassigned_official_splits_are_preserved() -> None:
    """Existing source train/test assignments are not re-split."""
    frame = _synthetic_reviews()
    frame.loc[frame["product_id"].eq("p-000"), "split"] = "train"
    frame.loc[frame["product_id"].eq("p-001"), "split"] = "test"
    partitions, _manifest, _content_hash = _split(frame)
    assert set(partitions["train"].loc[partitions["train"]["product_id"].eq("p-000"), "split"]) == {
        "train"
    }
    assert set(partitions["test"].loc[partitions["test"]["product_id"].eq("p-001"), "split"]) == {
        "test"
    }
