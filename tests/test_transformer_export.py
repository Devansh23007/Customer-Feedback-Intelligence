"""Tests for the local transformer upload bundle."""

import pandas as pd

from scripts.export_training_data import EXPORT_COLUMNS, export_frames, sha256_file


def test_export_frames_schema_and_hashes(tmp_path) -> None:
    frames = {}
    for split in ("train", "val", "test"):
        frames[split] = pd.DataFrame(
            {
                "review_id": [f"{split}-1", f"{split}-2", f"{split}-3"],
                "category": ["Electronics"] * 3,
                "text": ["bad", "average", "good"],
                "label": ["neg", "neu", "pos"],
                "split": [split] * 3,
                "source": ["amazon"] * 3,
                "rating": [1, 3, 5],
            }
        )
    gold = pd.DataFrame(
        {
            "review_id": ["gold-1"],
            "text": ["human checked"],
            "derived_label": ["pos"],
            "human_label": ["neg"],
        }
    )
    result = export_frames(frames, gold, tmp_path, split_hash="a" * 64)
    for split in ("train", "val", "test"):
        output = pd.read_parquet(tmp_path / f"{split}.parquet")
        assert output.columns.tolist() == EXPORT_COLUMNS
        assert output["split"].eq(split).all()
        assert result[split]["sha256"] == sha256_file(tmp_path / f"{split}.parquet")
    assert (tmp_path / "gold_sentiment.csv").is_file()
    assert result["split_manifest"]["manifest_sha256"] == "a" * 64
