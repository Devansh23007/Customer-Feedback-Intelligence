"""Create the slim Amazon-only files to upload for transformer training."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from cfip.models.baseline import eligible_rows
from cfip.utils.config import load_yaml
from cfip.utils.io import write_csv_atomic, write_parquet_atomic

EXPORT_COLUMNS = ["review_id", "category", "text", "label", "split"]
LABELS = ["neg", "neu", "pos"]


def sha256_file(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_frames(
    frames: dict[str, pd.DataFrame],
    gold: pd.DataFrame,
    output_dir: str | Path,
    *,
    split_hash: str,
) -> dict[str, dict[str, Any]]:
    """Filter synthetic or loaded partitions and write the upload bundle."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        if split not in frames:
            raise ValueError(f"Missing {split} source dataframe")
        eligible = eligible_rows(frames[split], expected_split=split)
        missing = set(EXPORT_COLUMNS).difference(eligible.columns)
        if missing:
            raise ValueError(f"{split} data missing export columns: {', '.join(sorted(missing))}")
        output = eligible.loc[:, EXPORT_COLUMNS].copy()
        output_path = destination / f"{split}.parquet"
        write_parquet_atomic(output, output_path, index=False)
        counts = output["label"].value_counts().reindex(LABELS, fill_value=0)
        summaries[split] = {
            "rows": len(output),
            "label_shares": (counts / len(output)).to_dict(),
            "sha256": sha256_file(output_path),
            "path": str(output_path),
        }
    required_gold = {"review_id", "text", "derived_label", "human_label"}
    missing_gold = required_gold.difference(gold.columns)
    if missing_gold:
        raise ValueError(f"Gold file missing columns: {', '.join(sorted(missing_gold))}")
    if gold.empty or gold["human_label"].astype(str).str.strip().eq("").any():
        raise ValueError("Gold CSV must contain completed human_label values before export")
    if set(gold["human_label"].unique()).difference(LABELS):
        raise ValueError("Gold CSV contains unsupported human labels")
    gold_path = destination / "gold_sentiment.csv"
    write_csv_atomic(gold, gold_path, index=False)
    summaries["gold"] = {
        "rows": len(gold),
        "label_shares": gold["human_label"].value_counts(normalize=True).to_dict(),
        "sha256": sha256_file(gold_path),
        "path": str(gold_path),
    }
    hash_path = destination / "split_manifest.sha256"
    hash_path.write_text(f"{split_hash}  split_manifest.parquet\n", encoding="utf-8")
    summaries["split_manifest"] = {
        "rows": None,
        "label_shares": {},
        "sha256": sha256_file(hash_path),
        "path": str(hash_path),
        "manifest_sha256": split_hash,
    }
    return summaries


def export_training_data(
    config_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Read configured local artifacts and write the Colab/Kaggle export bundle."""
    config = load_yaml(config_path)
    data = config["data"]
    frames = {split: pd.read_parquet(data[f"{split}_path"]) for split in ("train", "val", "test")}
    gold = pd.read_csv(config["gold"]["path"], keep_default_na=False)
    source_hash_path = Path(data["split_hash_path"])
    split_hash = source_hash_path.read_text(encoding="utf-8").split()[0]
    destination = Path(output_dir) if output_dir else Path("data/export")
    summaries = export_frames(frames, gold, destination, split_hash=split_hash)
    for name, summary in summaries.items():
        rows = summary["rows"] if summary["rows"] is not None else "n/a"
        print(f"{name}: rows={rows}; label_shares={summary['label_shares']}")
        print(f"{name}: sha256={summary['sha256']} ({summary['path']})")
    print(f"split_manifest: sha256={split_hash}")
    return summaries


def main() -> None:
    """Export eligible transformer training files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sentiment_baseline.yaml")
    parser.add_argument("--output-dir", default="data/export")
    args = parser.parse_args()
    export_training_data(args.config, args.output_dir)


if __name__ == "__main__":
    main()
