"""Tests for ABSA export hashes and Amazon sampling without inference/network."""

import json

import pandas as pd

from cfip.data.semeval_absa import _frame
from scripts.apply_absa_to_amazon import stratified_category_sample
from scripts.export_absa_data import export_absa_data, sha256_file


def test_export_absa_writes_split_parquets_and_hashes(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    frame = _frame(
        [
            {
                "sentence_id": "l:1",
                "domain": "laptops",
                "text": "battery",
                "aspect_terms": [{"start": 0, "end": 7, "term": "battery", "polarity": "pos"}],
                "apc_terms": [{"start": 0, "end": 7, "term": "battery", "polarity": "pos"}],
                "split": "train",
            }
        ]
    )
    for split in ("train", "val"):
        result = frame.copy()
        result["split"] = split
        result.to_parquet(processed / f"absa_{split}.parquet", index=False)
    config = {
        "seed": 1,
        "data": {"output_dir": str(processed), "export_dir": str(tmp_path / "export")},
    }
    hashes = export_absa_data(config)
    assert set(hashes) == {"train", "val"}
    assert (
        pd.read_parquet(tmp_path / "export" / "train.parquet").columns.tolist()
        == frame.columns.tolist()
    )
    saved = json.loads((tmp_path / "export" / "sha256.json").read_text(encoding="utf-8"))
    assert saved["train"] == sha256_file(tmp_path / "export" / "train.parquet")
    assert not (tmp_path / "export" / "test.parquet").exists()


def test_category_sample_is_seeded_and_only_uses_given_frame():
    frame = pd.DataFrame(
        {
            "review_id": [f"r-{index}" for index in range(100)],
            "category": ["A"] * 70 + ["B"] * 30,
        }
    )
    first = stratified_category_sample(frame, sample_size=20, seed=7)
    second = stratified_category_sample(frame, sample_size=20, seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert first["category"].value_counts().to_dict() == {"A": 14, "B": 6}
