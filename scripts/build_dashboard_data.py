"""Build precomputed dashboard parquet and JSON artifacts from TRAIN/VAL and docs/results."""

from __future__ import annotations

import argparse
import logging

from cfip.features.dashboard_data import run_build_dashboard_data
from cfip.utils.config import add_config_arguments, load_yaml

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """CLI entry point for building dashboard aggregates."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/dashboard.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    run_build_dashboard_data(config)


if __name__ == "__main__":
    main()
