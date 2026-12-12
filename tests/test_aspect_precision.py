"""Wilson interval and annotation validation checks."""

import pandas as pd
import pytest

from scripts.aspect_precision import precision_summary, wilson_interval


def test_wilson_interval_is_bounded_and_contains_observed_precision() -> None:
    estimate, lower, upper = wilson_interval(8, 10)

    assert estimate == 0.8
    assert 0 <= lower < estimate < upper <= 1


def test_precision_summary_reports_overall_and_per_category() -> None:
    frame = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B"],
            "human_ok": ["1", "0", "1", "1"],
        }
    )

    result = precision_summary(frame)

    assert result["overall"]["successes"] == 3
    assert result["overall"]["total"] == 4
    assert result["A"]["precision"] == 0.5
    assert result["B"]["precision"] == 1.0
    assert result["A"]["ci_lower"] < 0.5 < result["A"]["ci_upper"]


def test_precision_summary_rejects_blank_human_ok() -> None:
    frame = pd.DataFrame({"category": ["A", "B"], "human_ok": ["1", " "]})

    with pytest.raises(ValueError, match="blank rows"):
        precision_summary(frame)


def test_precision_summary_rejects_labels_other_than_zero_or_one() -> None:
    frame = pd.DataFrame({"category": ["A"], "human_ok": ["good"]})

    with pytest.raises(ValueError, match="only 1 or 0"):
        precision_summary(frame)
