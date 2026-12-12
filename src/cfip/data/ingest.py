"""Dataset loaders and canonical review schema validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict

from cfip.utils.config import load_yaml
from cfip.utils.io import write_parquet_atomic

LOGGER = logging.getLogger(__name__)
CANONICAL_COLUMNS = [
    "review_id",
    "source",
    "category",
    "product_id",
    "text",
    "text_raw",
    "rating",
    "label",
    "timestamp",
    "split",
]


class ReviewRecord(BaseModel):
    """Canonical review record shared by dataset loaders."""

    model_config = ConfigDict(extra="forbid")

    review_id: str
    source: Literal["amazon", "semeval", "twitter"]
    category: str
    product_id: str
    text: str
    text_raw: str
    rating: float | None
    label: Literal["neg", "neu", "pos"] | None
    timestamp: datetime | None
    split: str


class DatasetLoader(Protocol):
    """Common callable interface for a configured source loader."""

    def __call__(self, source_config: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
        """Load one configured data source into canonical review records."""


def map_rating_to_label(rating: object | None) -> Literal["neg", "neu", "pos"] | None:
    """Map integer or fractional 1-5 ratings to three sentiment labels."""
    if rating is None or pd.isna(rating):
        return None
    try:
        value = float(str(rating))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if 1 <= value <= 2:
        return "neg"
    if value == 3:
        return "neu"
    if 4 <= value <= 5:
        return "pos"
    return None


def validate_records(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Validate records and return columns in canonical schema order."""
    validated = [ReviewRecord.model_validate(record).model_dump() for record in records]
    return pd.DataFrame(validated, columns=CANONICAL_COLUMNS)


def _stable_review_id(source: str, category: str, values: Mapping[str, Any]) -> str:
    """Create a stable review ID from source fields when no ID is supplied."""
    identity = {
        "source": source,
        "category": category,
        "product_id": values.get("parent_asin") or values.get("product_id"),
        "text": values.get("text"),
        "rating": values.get("rating"),
        "timestamp": values.get("timestamp") or values.get("created_at"),
    }
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return f"{source}:{hashlib.sha256(encoded).hexdigest()}"


def _timestamp(value: object) -> datetime | None:
    """Convert an epoch-millisecond or date-like dataset value to UTC."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        epoch = float(value) / 1000 if abs(float(value)) >= 100_000_000_000 else float(value)
        return datetime.fromtimestamp(epoch, tz=UTC)
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return datetime.fromtimestamp(float(parsed.timestamp()), tz=UTC)


def _make_record(
    source: Literal["amazon", "semeval", "twitter"],
    category: str,
    product_id: object,
    text: object,
    *,
    rating: object | None = None,
    timestamp: object | None = None,
    review_id: object | None = None,
    label: Literal["neg", "neu", "pos"] | None = None,
    split: str = "unassigned",
) -> dict[str, Any]:
    """Build one validated canonical record from source fields."""
    raw_text = "" if text is None or pd.isna(text) else str(text)
    values = {"product_id": product_id, "text": raw_text, "rating": rating, "timestamp": timestamp}
    normalized_rating = None if rating is None or pd.isna(rating) else float(str(rating))
    chosen_label = label if label is not None else map_rating_to_label(normalized_rating)
    chosen_id = (
        str(review_id)
        if review_id is not None and not pd.isna(review_id)
        else _stable_review_id(source, category, values)
    )
    record = {
        "review_id": chosen_id,
        "source": source,
        "category": category,
        "product_id": str(product_id),
        "text": raw_text,
        "text_raw": raw_text,
        "rating": normalized_rating,
        "label": chosen_label,
        "timestamp": _timestamp(timestamp),
        "split": split,
    }
    return ReviewRecord.model_validate(record).model_dump()


def _amazon_record(category: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Map one Amazon Reviews 2023 row, using parent_asin for grouping."""
    product_id = row.get("parent_asin")
    if product_id is None or pd.isna(product_id) or not str(product_id).strip():
        raise ValueError(f"Amazon row in {category} is missing parent_asin")
    return _make_record(
        "amazon",
        category,
        product_id,
        row.get("text"),
        rating=row.get("rating"),
        timestamp=row.get("timestamp"),
        review_id=row.get("review_id"),
    )


def _load_amazon_category(
    dataset_id: str,
    category: str,
    cap: int,
    raw_dir: Path,
    raw_subdir: str,
) -> pd.DataFrame:
    """Read one Amazon category from Hugging Face or documented local Parquet."""
    if cap < 1:
        raise ValueError(f"Amazon cap for {category} must be positive")
    local_file = raw_dir / raw_subdir / f"{category}.parquet"
    try:
        from datasets import load_dataset

        dataset = load_dataset(dataset_id, f"raw_review_{category}", split="full", streaming=True)
        rows = list(islice(iter(dataset), cap))
    except Exception as error:
        if not local_file.is_file():
            raise RuntimeError(
                "Amazon automatic loading failed for "
                f"{category}; for the local fallback place a Parquet file at {local_file} "
                "with parent_asin, text, rating, and timestamp columns (review_id is optional)."
            ) from error
        LOGGER.warning(
            "Using local Amazon fallback file %s after automatic loader failure", local_file
        )
        rows = pd.read_parquet(local_file).head(cap).to_dict(orient="records")
    records = [_amazon_record(category, row) for row in rows]
    return validate_records(records)


def load_amazon(source_config: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
    """Load configured Amazon categories into canonical records."""
    dataset_id = str(source_config["dataset_id"])
    categories = source_config["categories"]
    caps = source_config["caps"]
    frames = [
        _load_amazon_category(
            dataset_id,
            str(category),
            int(caps[category]),
            raw_dir,
            str(source_config["raw_subdir"]),
        )
        for category in categories
    ]
    return pd.concat(frames, ignore_index=True) if frames else validate_records([])


def _semeval_category(filename: str) -> str:
    """Infer the SemEval domain from its official XML filename."""
    name = filename.casefold()
    if "restaurant" in name:
        return "Restaurants"
    if "laptop" in name:
        return "Laptops"
    raise ValueError(f"Cannot determine SemEval domain from filename: {filename}")


def _semeval_split(filename: str) -> str:
    """Keep the official SemEval train/test membership from its file name."""
    name = filename.casefold()
    if "train" in name:
        return "train"
    if "test" in name:
        return "test"
    raise ValueError(f"Cannot determine official SemEval split from filename: {filename}")


def load_semeval(source_config: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
    """Load official SemEval XML files from the configured raw directory."""
    source_dir = raw_dir / str(source_config["raw_subdir"])
    filenames = [str(name) for name in source_config["files"]]
    missing = [name for name in filenames if not (source_dir / name).is_file()]
    if missing:
        expected = ", ".join(str(source_dir / name) for name in missing)
        raise FileNotFoundError(f"Place the official SemEval XML files at: {expected}")

    records: list[dict[str, Any]] = []
    for filename in filenames:
        category = _semeval_category(filename)
        official_split = _semeval_split(filename)
        root = ET.parse(source_dir / filename).getroot()
        for sentence in root.iter("sentence"):
            sentence_id = sentence.attrib.get("id")
            text_node = sentence.find("text")
            if sentence_id is None or text_node is None or text_node.text is None:
                continue
            product_id = f"semeval:{category.casefold()}:{sentence_id}"
            records.append(
                _make_record(
                    "semeval",
                    category,
                    product_id,
                    text_node.text,
                    review_id=f"semeval:{category.casefold()}:{sentence_id}",
                    split=official_split,
                )
            )
    return validate_records(records)


def load_twitter(source_config: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
    """Load the local Twitter Customer Support CSV without modifying it."""
    source_dir = raw_dir / str(source_config["raw_subdir"])
    path = source_dir / str(source_config["file"])
    if not path.is_file():
        raise FileNotFoundError(f"Place the Twitter Customer Support CSV at {path}")
    cap = int(source_config["cap"])
    frame = pd.read_csv(path, nrows=cap)
    required = {"tweet_id", "text", "created_at", "in_response_to_tweet_id"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Twitter CSV is missing required columns: {', '.join(missing)}")
    records = []
    for row in frame.to_dict(orient="records"):
        tweet_id = row["tweet_id"]
        reply_to = row["in_response_to_tweet_id"]
        conversation_id = tweet_id if pd.isna(reply_to) else reply_to
        records.append(
            _make_record(
                "twitter",
                str(source_config["category"]),
                f"twitter-conversation:{conversation_id}",
                row["text"],
                timestamp=row["created_at"],
                review_id=f"twitter:{tweet_id}",
                split="test",
            )
        )
    return validate_records(records)


_SOURCE_LOADERS: dict[str, DatasetLoader] = {
    "amazon": load_amazon,
    "semeval": load_semeval,
    "twitter": load_twitter,
}


def ingest(config: Mapping[str, Any]) -> pd.DataFrame:
    """Load every enabled source through the shared loader interface."""
    sources = config["sources"]
    raw_dir = Path(config["paths"]["raw_dir"])
    frames: list[pd.DataFrame] = []
    for source_name, loader in _SOURCE_LOADERS.items():
        source_config = sources[source_name]
        if source_config.get("enabled", True):
            frames.append(loader(source_config, raw_dir))
    if not frames:
        raise ValueError("At least one data source must be enabled")
    result = pd.concat(frames, ignore_index=True)
    return result.loc[:, CANONICAL_COLUMNS]


def run_ingestion(config_path: str | Path) -> Path:
    """Run configured source loaders and write the interim Parquet artifact."""
    config = load_yaml(config_path)
    frame = ingest(config)
    output_path = Path(config["paths"]["ingested_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(frame, output_path, index=False)
    LOGGER.info("Wrote ingested review data to %s", output_path)
    return output_path


def main() -> None:
    """Run the ingestion command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the data YAML config")
    args = parser.parse_args()
    run_ingestion(args.config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
