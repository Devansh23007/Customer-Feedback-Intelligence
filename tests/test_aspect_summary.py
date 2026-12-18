"""Tests for ABSA aspect complaint summary aggregation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cfip.features.aspect_summary import run_aspect_summary, summarize_aspects


def test_summarize_aspects_filters_flags_and_aggregates_all_and_category() -> None:
    frame = pd.DataFrame(
        [
            {
                "review_id": "r1",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "battery_old",
                "canonical_aspect_final": "battery",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            },
            {
                "review_id": "r2",
                "category": "Electronics",
                "polarity": "pos",
                "canonical_aspect": "battery_old",
                "canonical_aspect_final": "battery",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            },
            {
                "review_id": "r1",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "battery_old",
                "canonical_aspect_final": "battery",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            },
            {
                "review_id": "r3",
                "category": "Home_and_Kitchen",
                "polarity": "neu",
                "canonical_aspect": "battery_old",
                "canonical_aspect_final": "battery",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            },
            {
                "review_id": "r4",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "dropped_term",
                "canonical_aspect_final": "dropped_term",
                "is_dropped": True,
                "is_generic": False,
                "is_rare": False,
            },
            {
                "review_id": "r5",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "generic_term",
                "canonical_aspect_final": "generic_term",
                "is_dropped": False,
                "is_generic": True,
                "is_rare": False,
            },
            {
                "review_id": "r6",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "rare_term",
                "canonical_aspect_final": "rare_term",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": True,
            },
            {
                "review_id": "r7",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "   ",
                "canonical_aspect_final": "   ",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            },
        ]
    )
    summary = summarize_aspects(frame, min_mentions=2)
    assert set(summary["canonical_aspect"]) == {"battery"}
    all_row = summary.loc[summary["category"].eq("ALL")].iloc[0]
    assert int(all_row["mentions"]) == 4
    assert int(all_row["pos"]) == 1
    assert int(all_row["neu"]) == 1
    assert int(all_row["neg"]) == 2
    assert float(all_row["neg_share"]) == 0.5
    assert int(all_row["review_count"]) == 3
    elec_row = summary.loc[summary["category"].eq("Electronics")].iloc[0]
    assert int(elec_row["mentions"]) == 3
    assert int(elec_row["review_count"]) == 2


def test_run_aspect_summary_skips_trends_without_timestamp(tmp_path: Path) -> None:
    in_path = tmp_path / "aspects.parquet"
    export_path = tmp_path / "train.parquet"
    out_path = tmp_path / "aspect_summary.parquet"
    trends_path = tmp_path / "aspect_trends.parquet"
    pd.DataFrame(
        [
            {
                "review_id": "r1",
                "category": "Electronics",
                "polarity": "neg",
                "canonical_aspect": "screen",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            }
        ]
    ).to_parquet(in_path, index=False)
    pd.DataFrame([{"review_id": "r1", "text": "bad screen"}]).to_parquet(export_path, index=False)
    result = run_aspect_summary(
        {
            "min_mentions": 1,
            "top_n": 5,
            "data": {"input_path": str(in_path), "review_export_paths": [str(export_path)]},
            "output": {"summary_path": str(out_path), "trends_path": str(trends_path)},
        }
    )
    assert out_path.is_file()
    assert not trends_path.exists()
    assert result["trends_written"] is False
