"""Tests for ABSA export hashes and Amazon sampling without inference/network."""

import json

import pandas as pd

from cfip.data.semeval_absa import _frame
from scripts.apply_absa_to_amazon import (
    apply_to_sample,
    load_amazon_partition,
    stratified_category_sample,
)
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


def test_load_slim_amazon_exports_for_train_and_val_only(tmp_path):
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    for path, split in ((train_path, "train"), (val_path, "val")):
        pd.DataFrame(
            {
                "review_id": [f"{split}-1"],
                "category": ["Electronics"],
                "text": ["The battery lasts all day."],
                "label": ["pos"],
                "split": [split],
            }
        ).to_parquet(path, index=False)

    train = load_amazon_partition(train_path, expected_split="train", input_format="export")
    val = load_amazon_partition(val_path, expected_split="val", input_format="export")

    assert train["review_id"].tolist() == ["train-1"]
    assert val["review_id"].tolist() == ["val-1"]


def test_apply_sample_reads_only_configured_train_and_val_exports(tmp_path):
    train_path = tmp_path / "train.parquet"
    val_path = tmp_path / "val.parquet"
    for path, split, review_id in (
        (train_path, "train", "train-1"),
        (val_path, "val", "val-1"),
    ):
        pd.DataFrame(
            {
                "review_id": [review_id],
                "category": ["Electronics"],
                "text": ["The battery lasts all day."],
                "label": ["pos"],
                "split": [split],
            }
        ).to_parquet(path, index=False)

    class FakePipeline:
        def predict_batch(self, texts):
            return [[{"term": "battery", "polarity": "pos", "confidence": 0.9}] for _text in texts]

    output_path = tmp_path / "insights" / "aspects_raw.parquet"
    config = {
        "seed": 5,
        "data": {
            "amazon_input_format": "export",
            "amazon_train_path": str(train_path),
            "amazon_val_path": str(val_path),
            "amazon_sample_size": 2,
            "amazon_chunk_size": 1,
            "amazon_output_path": str(output_path),
            "amazon_quality_path": str(tmp_path / "insights" / "quality.csv"),
            "test_path": str(tmp_path / "test.parquet"),
        },
    }

    result = apply_to_sample(config, pipeline=FakePipeline())

    assert set(result["review_id"]) == {"train-1", "val-1"}
    assert output_path.is_file()
    assert not (tmp_path / "test.parquet").exists()
