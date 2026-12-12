"""Deterministic product-group train/validation/test splitting."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from cfip.utils.config import load_yaml
from cfip.utils.io import write_parquet_atomic

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")


def _split_score(
    group_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    group_sizes: np.ndarray,
    group_label_counts: np.ndarray,
    targets: tuple[float, float, float],
) -> float:
    """Score row-ratio and label-distribution deviation for one candidate."""
    total_rows = float(group_sizes.sum())
    total_label_counts = group_label_counts.sum(axis=0)
    total_label_rows = float(total_label_counts.sum())
    score = 0.0
    for indices, target in zip(group_indices, targets, strict=True):
        rows = float(group_sizes[indices].sum())
        score += abs(rows / total_rows - target)
        labels = group_label_counts[indices].sum(axis=0)
        if total_label_rows and labels.sum():
            score += float(
                np.abs(labels / labels.sum() - total_label_counts / total_label_rows).mean()
            )
    return score


def split_dataframe(
    frame: pd.DataFrame,
    *,
    seed: int,
    candidate_count: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, str]:
    """Group split records and return partitions, review manifest, and manifest hash."""
    required = {"review_id", "product_id", "label"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Split input is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Cannot split an empty dataframe")
    if frame["review_id"].isna().any() or frame["review_id"].duplicated().any():
        raise ValueError("review_id values must be present and unique before splitting")
    if frame["product_id"].isna().any():
        raise ValueError("product_id values must be present before splitting")
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")

    targets = (train_ratio, validation_ratio, test_ratio)
    if any(value <= 0 for value in targets) or not np.isclose(sum(targets), 1.0):
        raise ValueError("Split ratios must be positive and sum to 1")

    group_ids = frame["product_id"].astype(str)
    input_splits = frame.get("split", pd.Series("unassigned", index=frame.index))
    input_splits = input_splits.fillna("unassigned").astype(str)
    invalid_splits = set(input_splits.unique()).difference({"unassigned", *SPLITS})
    if invalid_splits:
        raise ValueError(f"Unknown split values: {', '.join(sorted(invalid_splits))}")
    fixed = pd.DataFrame({"product_id": group_ids, "split": input_splits})
    fixed = fixed.loc[fixed["split"].ne("unassigned")]
    conflicts = fixed.groupby("product_id")["split"].nunique()
    if conflicts.gt(1).any():
        raise ValueError("A product_id has conflicting preassigned splits")
    assignments = dict(fixed.drop_duplicates("product_id").itertuples(index=False, name=None))
    remaining_mask = input_splits.eq("unassigned") & ~group_ids.isin(assignments)
    remaining_frame = frame.loc[remaining_mask]
    remaining_groups = group_ids.loc[remaining_mask]
    if not remaining_frame.empty:
        group_sizes_series = remaining_groups.value_counts(sort=False)
        product_ids = group_sizes_series.index.to_numpy()
        if len(product_ids) < 3:
            raise ValueError("At least three distinct unassigned product_id groups are required")

        label_values = remaining_frame["label"].dropna().astype(str)
        labels = sorted(label_values.unique().tolist())
        group_frame = pd.DataFrame(
            {"product_id": remaining_groups, "label": remaining_frame["label"]}
        )
        if labels:
            label_counts_frame = pd.crosstab(
                group_frame["product_id"], group_frame["label"]
            ).reindex(index=product_ids, columns=labels, fill_value=0)
            group_label_counts = label_counts_frame.to_numpy(dtype=float)
        else:
            group_label_counts = np.zeros((len(product_ids), 0), dtype=float)
        group_sizes = group_sizes_series.reindex(product_ids).to_numpy(dtype=float)

        x_groups = np.arange(len(product_ids))
        outer_splitter = GroupShuffleSplit(
            n_splits=candidate_count,
            test_size=validation_ratio + test_ratio,
            random_state=seed,
        )
        best_score = float("inf")
        best_indices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        inner_test_ratio = test_ratio / (validation_ratio + test_ratio)
        for outer_number, (train_indices, holdout_indices) in enumerate(
            outer_splitter.split(x_groups, groups=product_ids)
        ):
            holdout_ids = product_ids[holdout_indices]
            inner_splitter = GroupShuffleSplit(
                n_splits=candidate_count,
                test_size=inner_test_ratio,
                random_state=seed + outer_number,
            )
            holdout_x = np.arange(len(holdout_indices))
            for val_local, test_local in inner_splitter.split(holdout_x, groups=holdout_ids):
                candidate_indices: tuple[np.ndarray, np.ndarray, np.ndarray] = (
                    train_indices,
                    holdout_indices[val_local],
                    holdout_indices[test_local],
                )
                if any(len(indices) == 0 for indices in candidate_indices):
                    continue
                score = _split_score(candidate_indices, group_sizes, group_label_counts, targets)
                if score < best_score:
                    best_score = score
                    best_indices = candidate_indices
        if best_indices is None:
            raise ValueError(
                "Unable to construct group splits; check the number and sizes of groups"
            )

        group_split = np.empty(len(product_ids), dtype=object)
        for name, split_group_indices in zip(SPLITS, best_indices, strict=True):
            group_split[split_group_indices] = name
        assignments.update(dict(zip(product_ids, group_split, strict=True)))
    row_splits = group_ids.map(assignments)
    if row_splits.isna().any():
        raise ValueError("A product_id did not receive a split assignment")
    partitions = {
        name: frame.loc[row_splits.eq(name)].copy().assign(split=name).reset_index(drop=True)
        for name in SPLITS
    }
    manifest = pd.DataFrame(
        {"review_id": frame["review_id"].astype(str), "split": row_splits.astype(str)}
    ).sort_values("review_id", kind="stable", ignore_index=True)
    serialized = json.dumps(
        manifest.to_dict(orient="records"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    content_hash = hashlib.sha256(serialized).hexdigest()
    return partitions, manifest, content_hash


def run_split(config_path: str | Path) -> tuple[pd.DataFrame, str]:
    """Split the configured cleaned Parquet file and persist all outputs."""
    config: dict[str, Any] = load_yaml(config_path)
    paths = config["paths"]
    split_config = config["split"]
    frame = pd.read_parquet(paths["cleaned_file"])
    partitions, manifest, content_hash = split_dataframe(
        frame,
        seed=int(config["seed"]),
        candidate_count=int(split_config["candidate_count"]),
        train_ratio=float(split_config["train_ratio"]),
        validation_ratio=float(split_config["validation_ratio"]),
        test_ratio=float(split_config["test_ratio"]),
    )
    processed_dir = Path(paths["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_files = {
        "train": paths["train_file"],
        "val": paths["val_file"],
        "test": paths["test_file"],
    }
    for split_name, partition in partitions.items():
        write_parquet_atomic(partition, output_files[split_name], index=False)
    manifest_path = Path(paths["split_manifest_file"])
    write_parquet_atomic(manifest, manifest_path, index=False)
    Path(paths["split_hash_file"]).write_text(
        f"{content_hash}  {manifest_path.name}\n", encoding="utf-8"
    )
    LOGGER.info("Wrote split artifacts to %s (manifest sha256 %s)", processed_dir, content_hash)
    return manifest, content_hash


def main() -> None:
    """Run the splitting command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the data YAML config")
    args = parser.parse_args()
    run_split(args.config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
