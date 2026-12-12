"""Export local SemEval ABSA Parquet files for notebook training."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from cfip.data.semeval_absa import ASPECT_COLUMNS
from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_absa_data(config: dict[str, Any], *, include_test: bool = False) -> dict[str, str]:
    """Copy prepared slim split files to the configured export directory and hash each."""
    set_seed(int(config["seed"]))
    source_dir = Path(config["data"]["output_dir"])
    destination = Path(config["data"]["export_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val"] + (["test"] if include_test else [])
    digests: dict[str, str] = {}
    for split in splits:
        source = source_dir / f"absa_{split}.parquet"
        frame = pd.read_parquet(source)
        missing = set(ASPECT_COLUMNS).difference(frame.columns)
        if missing:
            raise ValueError(f"{source} is missing columns: {', '.join(sorted(missing))}")
        output = destination / f"{split}.parquet"
        write_parquet_atomic(frame.loc[:, ASPECT_COLUMNS], output, index=False)
        digests[split] = sha256_file(output)
        LOGGER.info("%s: rows=%d sha256=%s", output, len(frame), digests[split])
    hash_path = destination / "sha256.json"
    hash_path.write_text(json.dumps(digests, indent=2), encoding="utf-8")
    return digests


def main() -> None:
    """Export TRAIN/VAL and export TEST only when explicitly requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/absa_ate.yaml")
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(load_yaml(args.config), args.override)
    else:
        config = load_yaml(args.config)
    export_absa_data(config, include_test=args.eval_test)


if __name__ == "__main__":
    main()
