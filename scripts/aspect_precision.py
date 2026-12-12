"""Report human-labeled aspect precision with Wilson 95% confidence intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

WILSON_Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int) -> tuple[float, float, float]:
    """Return the observed proportion and Wilson 95% interval."""
    if total < 1 or successes < 0 or successes > total:
        raise ValueError("successes and total must satisfy 0 <= successes <= total and total > 0")
    proportion = successes / total
    z_squared = WILSON_Z_95**2
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    margin = (
        WILSON_Z_95
        * ((proportion * (1 - proportion) / total + z_squared / (4 * total**2)) ** 0.5)
        / denominator
    )
    return proportion, max(0.0, center - margin), min(1.0, center + margin)


def precision_summary(frame: pd.DataFrame) -> dict[str, dict[str, int | float]]:
    """Calculate overall and per-category precision after validating annotations."""
    missing = {"category", "human_ok"}.difference(frame.columns)
    if missing:
        raise ValueError(f"Annotation CSV missing columns: {', '.join(sorted(missing))}")
    labels = frame["human_ok"].astype(str).str.strip()
    if labels.eq("").any():
        raise ValueError("human_ok has blank rows; fill every annotation with 1 or 0")
    invalid = sorted(set(labels).difference({"0", "1"}))
    if invalid:
        raise ValueError(f"human_ok must contain only 1 or 0; found: {', '.join(invalid)}")
    if frame.empty:
        raise ValueError("Annotation CSV contains no rows")

    labeled = frame.assign(_human_ok=labels)
    summaries: dict[str, dict[str, int | float]] = {}
    groups = [("overall", labeled), *list(labeled.groupby("category", dropna=False, sort=True))]
    for name, group in groups:
        total = len(group)
        successes = int(group["_human_ok"].eq("1").sum())
        proportion, lower, upper = wilson_interval(successes, total)
        summaries[str(name)] = {
            "successes": successes,
            "total": total,
            "precision": proportion,
            "ci_lower": lower,
            "ci_upper": upper,
        }
    return summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args(argv)
    try:
        summaries = precision_summary(pd.read_csv(args.csv_path, dtype=str, keep_default_na=False))
    except ValueError as error:
        parser.error(str(error))

    for name, result in summaries.items():
        print(
            f"{name}: {result['successes']}/{result['total']} = {result['precision']:.4f}; "
            f"Wilson 95% CI [{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]"
        )


if __name__ == "__main__":
    main()
