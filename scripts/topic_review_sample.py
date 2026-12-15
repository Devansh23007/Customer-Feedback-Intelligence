"""Create a blind human-review sample from the largest fitted topics."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from cfip.models.topics import create_topic_review_sample
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_csv_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Write ten review examples for each of the twenty largest topics."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/topics.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    set_seed(int(config["seed"]))
    assignments = pd.read_parquet(config["output"]["assignments_path"])
    train = pd.read_parquet(config["data"]["train_path"])
    val = pd.read_parquet(config["data"]["val_path"])
    reviews = pd.concat([train, val], ignore_index=True)
    sample_config = config["review_sample"]
    sample = create_topic_review_sample(
        assignments,
        reviews,
        largest_topic_count=int(sample_config["largest_topic_count"]),
        sample_per_topic=int(sample_config["sample_per_topic"]),
        seed=int(config["seed"]),
    )
    write_csv_atomic(sample, config["output"]["review_sample_path"], index=False)
    LOGGER.info("Wrote %d blind topic-review rows", len(sample))


if __name__ == "__main__":
    main()
