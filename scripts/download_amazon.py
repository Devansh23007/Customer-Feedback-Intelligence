"""Stream a sample of Amazon Reviews 2023 into data/raw/amazon/<Category>.parquet."""

import gzip
import io
import itertools
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_url

from cfip.utils.io import write_parquet_atomic

CATEGORIES = ["Electronics", "Home_and_Kitchen", "Beauty_and_Personal_Care"]
N_PER_CATEGORY = 200_000
OUT_DIR = Path("data/raw/amazon")
UCSD_BASE = "https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/review_categories"


def sources(category: str) -> Iterator[tuple[str, str, bool]]:
    """Yield (name, url, is_gzip) candidates in order of preference."""
    hf_url = hf_hub_url(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw/review_categories/{category}.jsonl",
        repo_type="dataset",
    )
    yield "huggingface", hf_url, False
    yield "ucsd", f"{UCSD_BASE}/{category}.jsonl.gz", True


def read_reviews(url: str, is_gzip: bool, n: int) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if is_gzip:
            stream = gzip.open(resp, "rt", encoding="utf-8")
        else:
            stream = io.TextIOWrapper(resp, encoding="utf-8")
        return [json.loads(line) for line in itertools.islice(stream, n)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        for name, url, is_gzip in sources(category):
            try:
                records = read_reviews(url, is_gzip, N_PER_CATEGORY)
            except Exception as exc:  # noqa: BLE001
                print(f"[{category}] {name} failed: {exc}")
                continue
            df = pd.DataFrame(
                {
                    "parent_asin": [r.get("parent_asin") for r in records],
                    "text": [r.get("text") for r in records],
                    "rating": [r.get("rating") for r in records],
                    "timestamp": [r.get("timestamp") for r in records],
                }
            )
            path = OUT_DIR / f"{category}.parquet"
            write_parquet_atomic(df, path, index=False)
            print(f"[{category}] saved {len(df)} rows from {name} -> {path}")
            break
        else:
            print(f"[{category}] ALL SOURCES FAILED")


if __name__ == "__main__":
    main()
