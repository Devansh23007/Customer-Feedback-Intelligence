"""Regression check for group leakage in existing processed split artifacts."""

from pathlib import Path

import pandas as pd
import pytest


def test_real_processed_splits_have_no_product_overlap() -> None:
    """Check real train/val/test parquet files when they exist locally."""
    paths = {
        name: Path(f"data/processed/{name}.parquet")
        for name in ("train", "val", "test")
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        pytest.skip(f"Real split artifacts absent; skipped leakage regression: {', '.join(missing)}")
    groups = {
        name: set(pd.read_parquet(path, columns=["product_id"])["product_id"].dropna().astype(str))
        for name, path in paths.items()
    }
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])
