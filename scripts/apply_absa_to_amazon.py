"""Apply saved ABSA models to a seeded Amazon TRAIN/VAL sample, resumably."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.models.absa_pipeline import ABSAPipeline
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


def stratified_category_sample(frame: pd.DataFrame, *, sample_size: int, seed: int) -> pd.DataFrame:
    """Take a deterministic proportional sample across product categories."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if frame.empty:
        raise ValueError("cannot stratify-sample an empty Amazon frame")
    target_size = min(sample_size, len(frame))
    counts = frame["category"].value_counts().sort_index()
    exact = counts / counts.sum() * target_size
    allocation = np.floor(exact).astype(int)
    remainder = target_size - int(allocation.sum())
    fractional_order = sorted(
        counts.index, key=lambda key: (-(exact[key] - allocation[key]), str(key))
    )
    for category in fractional_order[:remainder]:
        allocation[category] += 1
    samples = []
    for index, category in enumerate(counts.index):
        group = frame.loc[frame["category"].eq(category)]
        samples.append(group.sample(n=int(allocation[category]), random_state=seed + index))
    return pd.concat(samples).sort_values("review_id").reset_index(drop=True)


def load_amazon_partition(
    path: str | Path, *, expected_split: str, input_format: str
) -> pd.DataFrame:
    """Load one configured Amazon partition in processed or slim-export format."""
    frame = pd.read_parquet(path)
    if input_format == "processed":
        from cfip.models.baseline import eligible_rows

        return eligible_rows(frame, expected_split=expected_split)
    if input_format == "export":
        from cfip.models.transformer import validate_export_frame

        return validate_export_frame(frame, expected_split=expected_split)
    raise ValueError("amazon_input_format must be 'processed' or 'export'")


def apply_to_sample(
    config: dict[str, Any], *, pipeline: ABSAPipeline | None = None
) -> pd.DataFrame:
    """Load only eligible TRAIN/VAL rows, resume completed chunks, and write outputs."""
    set_seed(int(config["seed"]))
    input_format = str(config["data"].get("amazon_input_format", "processed"))
    train = load_amazon_partition(
        config["data"]["amazon_train_path"],
        expected_split="train",
        input_format=input_format,
    )
    validation = load_amazon_partition(
        config["data"]["amazon_val_path"],
        expected_split="val",
        input_format=input_format,
    )
    source = pd.concat([train, validation], ignore_index=True)
    sample = stratified_category_sample(
        source,
        sample_size=int(config["data"]["amazon_sample_size"]),
        seed=int(config["seed"]),
    )
    active_pipeline = pipeline or ABSAPipeline(
        config["ate_model_dir"],
        config["apc_model_dir"],
        ate_max_length=int(config["ate_max_length"]),
        apc_max_length=int(config["apc_max_length"]),
        ate_batch_size=int(config["inference"]["ate_batch_size"]),
        apc_batch_size=int(config["inference"]["apc_batch_size"]),
    )
    output_path = Path(config["data"]["amazon_output_path"])
    chunks_dir = output_path.parent / f".{output_path.stem}_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256("\n".join(sample["review_id"].astype(str)).encode("utf-8")).hexdigest()
    manifest_path = chunks_dir / "sample_manifest.json"
    manifest = {"sample_sha256": digest, "seed": int(config["seed"]), "sample_size": len(sample)}
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(
            "Existing aspect chunks were made for a different sample; move the chunks "
            "directory before starting over"
        )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    chunk_size = int(config["data"]["amazon_chunk_size"])
    if chunk_size < 1:
        raise ValueError("amazon_chunk_size must be positive")
    for chunk_index, start in enumerate(range(0, len(sample), chunk_size)):
        chunk_path = chunks_dir / f"part-{chunk_index:05d}.parquet"
        if chunk_path.exists():
            continue
        chunk = sample.iloc[start : start + chunk_size]
        predicted = active_pipeline.predict_batch(chunk["text"].astype(str).tolist())
        rows = []
        for source_row, aspects in zip(chunk.to_dict(orient="records"), predicted, strict=True):
            for aspect in aspects:
                rows.append(
                    {
                        "review_id": str(source_row["review_id"]),
                        "category": str(source_row["category"]),
                        "term": str(aspect["term"]),
                        "polarity": str(aspect["polarity"]),
                        "confidence": float(aspect["confidence"]),
                    }
                )
        temp_path = chunk_path.with_suffix(".tmp.parquet")
        pd.DataFrame(
            rows, columns=["review_id", "category", "term", "polarity", "confidence"]
        ).to_parquet(temp_path, index=False)
        temp_path.replace(chunk_path)
        LOGGER.info("Completed chunk %d (%d reviews)", chunk_index + 1, len(chunk))
    expected_chunks = len(range(0, len(sample), chunk_size))
    chunk_paths = sorted(chunks_dir.glob("part-*.parquet"))
    if len(chunk_paths) != expected_chunks:
        raise RuntimeError("Some aspect chunks are missing; rerun to resume remaining chunks")
    aspects = pd.concat([pd.read_parquet(path) for path in chunk_paths], ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.with_suffix(".tmp.parquet")
    aspects.to_parquet(temp_output, index=False)
    temp_output.replace(output_path)
    review_text = sample[["review_id", "text"]]
    quality = aspects.merge(review_text, on="review_id", how="left")
    quality = quality.sample(n=min(100, len(quality)), random_state=int(config["seed"]))
    quality["human_ok"] = ""
    quality_path = Path(config["data"]["amazon_quality_path"])
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    quality[["review_id", "text", "category", "term", "polarity", "confidence", "human_ok"]].to_csv(
        quality_path, index=False
    )
    return aspects


def main() -> None:
    """Run resumable Amazon aspect extraction with the configured sample and paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/absa_pipeline.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    apply_to_sample(config)


if __name__ == "__main__":
    main()
