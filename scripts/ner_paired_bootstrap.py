"""Compute paired review-bootstrap micro-F1 differences (transformer minus rules) on NER test."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.utils.io import atomic_write

LOGGER = logging.getLogger(__name__)
SEEDS = (13, 29, 42, 71, 101)


def _load_entity_sets(
    path: Path,
) -> dict[str, tuple[set[tuple[int, int, str]], set[tuple[int, int, str]]]]:
    """Load per-review gold and predicted entity sets keyed by review_id."""
    frame = pd.read_parquet(path)
    records: dict[str, tuple[set[tuple[int, int, str]], set[tuple[int, int, str]]]] = {}
    for row in frame.itertuples(index=False):
        gold = {(int(s), int(e), str(lbl)) for s, e, lbl in json.loads(str(row.gold_entities))}
        pred = {(int(s), int(e), str(lbl)) for s, e, lbl in json.loads(str(row.predicted_entities))}
        records[str(row.review_id)] = (gold, pred)
    return records


def _micro_f1(
    review_ids: list[str],
    records: dict[str, tuple[set[tuple[int, int, str]], set[tuple[int, int, str]]]],
) -> float:
    """Compute entity-level micro-F1 over the given review_id sample."""
    tp = pred_total = gold_total = 0
    for rid in review_ids:
        gold, pred = records[rid]
        tp += len(gold & pred)
        pred_total += len(pred)
        gold_total += len(gold)
    precision = tp / pred_total if pred_total else 0.0
    recall = tp / gold_total if gold_total else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def main() -> None:
    """Run paired bootstrap comparison between rules and each transformer NER seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules-predictions", default="models/ner/rules/predictions_test.parquet")
    parser.add_argument("--transformer-dir", default="models/ner/transformer")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="docs/results/ner-comparison/paired_bootstrap.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rules_records = _load_entity_sets(Path(args.rules_predictions))
    ordered_ids = sorted(rules_records)
    rng = np.random.default_rng(args.seed)
    resamples = [
        rng.choice(ordered_ids, size=len(ordered_ids), replace=True).tolist()
        for _ in range(args.resamples)
    ]
    rules_point = _micro_f1(ordered_ids, rules_records)
    rules_boot = [_micro_f1(sample, rules_records) for sample in resamples]

    results: dict[str, Any] = {
        "resamples": args.resamples,
        "seed": args.seed,
        "review_count": len(ordered_ids),
        "rules_micro_f1": rules_point,
        "seeds": {},
    }
    for seed in SEEDS:
        seed_path = Path(args.transformer_dir) / f"predictions_test_seed_{seed}.parquet"
        tf_records = _load_entity_sets(seed_path)
        if tf_records.keys() != rules_records.keys():
            raise ValueError(f"Review IDs differ between rules and transformer seed {seed}")
        tf_point = _micro_f1(ordered_ids, tf_records)
        diffs = [
            _micro_f1(sample, tf_records) - r_f1
            for sample, r_f1 in zip(resamples, rules_boot, strict=True)
        ]
        ci_low, ci_high = (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))
        diff = tf_point - rules_point
        results["seeds"][str(seed)] = {
            "transformer_micro_f1": tf_point,
            "rules_micro_f1": rules_point,
            "difference": diff,
            "ci_95": [ci_low, ci_high],
            "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        }
        LOGGER.info(
            "seed=%d transformer=%.4f rules=%.4f diff=%+.4f "
            "95%% CI=[%+.4f, %+.4f] excludes_zero=%s",
            seed,
            tf_point,
            rules_point,
            diff,
            ci_low,
            ci_high,
            ci_low > 0.0 or ci_high < 0.0,
        )

    out_path = Path(args.output)
    payload = json.dumps(results, indent=2) + "\n"
    atomic_write(out_path, lambda tmp: tmp.write_text(payload, encoding="utf-8"))


if __name__ == "__main__":
    main()
