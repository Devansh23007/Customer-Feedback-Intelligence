"""Tests for dashboard data builders, HTML escaping, and Streamlit AppTest pages."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cfip.features.dashboard_data import (
    build_aspect_examples,
    build_models_summary,
    build_sentiment_by_category,
    build_sentiment_trend,
    build_topic_examples,
)


def test_pure_dashboard_aggregations() -> None:
    reviews = pd.DataFrame(
        [
            {
                "review_id": "r1",
                "category": "Electronics",
                "label": "pos",
                "text": "Good battery",
                "timestamp": "2023-01-15",
            },
            {
                "review_id": "r2",
                "category": "Electronics",
                "label": "neg",
                "text": "Bad battery",
                "timestamp": "2023-01-20",
            },
            {
                "review_id": "r3",
                "category": "Electronics",
                "label": None,
                "text": "Unlabeled",
                "timestamp": "2023-01-25",
            },
        ]
    )
    sent = build_sentiment_by_category(reviews)
    assert len(sent) == 2
    assert sent["share"].sum() == pytest.approx(1.0)

    trend = build_sentiment_trend(reviews)
    assert trend is not None
    assert set(trend["month"]) == {"2023-01"}
    assert build_sentiment_trend(reviews.drop(columns=["timestamp"])) is None

    aspects_norm = pd.DataFrame(
        [
            {
                "review_id": "r1",
                "category": "Electronics",
                "polarity": "pos",
                "canonical_aspect_final": "battery",
                "is_dropped": False,
                "is_generic": False,
                "is_rare": False,
            }
        ]
    )
    aspect_summary = pd.DataFrame(
        [{"category": "ALL", "canonical_aspect": "battery", "mentions": 10}]
    )
    ex = build_aspect_examples(aspects_norm, aspect_summary, reviews, max_chars=5)
    assert len(ex) == 1
    assert ex.iloc[0]["text"] == "Good "

    topics = pd.DataFrame(
        [{"topic_id": 0, "review_id": "r2", "category": "Electronics", "reassigned": True}]
    )
    tex = build_topic_examples(topics, reviews)
    assert len(tex) == 1
    assert bool(tex.iloc[0]["reassigned"]) is True


def test_build_models_summary_excludes_superseded(tmp_path: Path) -> None:
    (tmp_path / "ner-rules").mkdir()
    (tmp_path / "ner-rules" / "metrics_test.json").write_text(
        json.dumps({"micro": {"f1": 0.29}}), encoding="utf-8"
    )
    (tmp_path / "ner-rules" / "metrics_test_pre_label_fix.json").write_text(
        json.dumps({"micro": {"f1": 0.42}}), encoding="utf-8"
    )
    (tmp_path / "absa-end-to-end").mkdir()
    (tmp_path / "absa-end-to-end" / "end_to_end_metrics_test_before_fix.json").write_text(
        json.dumps({"combined": {"f1": 0.59}}), encoding="utf-8"
    )
    summary = build_models_summary(tmp_path)
    assert summary["ner"]["rules_test"]["micro"]["f1"] == 0.29
    assert len(summary["superseded"]) == 2
    assert all(
        "pre_label_fix" in item["source_file"] or "before_fix" in item["source_file"]
        for item in summary["superseded"]
    )


def test_highlight_html_escapes_script_and_handles_overlaps() -> None:
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from dashboard.utils import render_highlighted_entities_html

    text = "<script>alert(1)</script> Sony camera"
    entities = [
        {"start": 26, "end": 30, "label": "BRAND"},
        {"start": 26, "end": 37, "label": "PRODUCT"},
        {"start": 0, "end": 8, "label": "FEATURE"},
    ]
    rendered = render_highlighted_entities_html(text, entities)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "Sony camera" in rendered
    assert "PRODUCT" in rendered
    assert "BRAND" not in rendered


@pytest.mark.parametrize(
    "page_path",
    [
        "dashboard/app.py",
        "dashboard/pages/1_Overview.py",
        "dashboard/pages/2_Aspects.py",
        "dashboard/pages/3_Topics.py",
        "dashboard/pages/4_Try_it.py",
        "dashboard/pages/5_Models.py",
    ],
)
def test_streamlit_pages_render_without_exception(
    page_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    pd.DataFrame(
        [
            {"category": "Electronics", "label": "pos", "count": 8, "share": 0.8},
            {"category": "Electronics", "label": "neg", "count": 2, "share": 0.2},
        ]
    ).to_parquet(tmp_path / "sentiment_by_category.parquet", index=False)
    pd.DataFrame(
        [
            {
                "category": "Electronics",
                "month": "2023-01",
                "label": "neg",
                "count": 2,
                "share": 0.2,
            }
        ]
    ).to_parquet(tmp_path / "sentiment_trend.parquet", index=False)
    pd.DataFrame(
        [
            {
                "category": "ALL",
                "canonical_aspect": "battery",
                "mentions": 150,
                "pos": 100,
                "neu": 20,
                "neg": 30,
                "neg_share": 0.2,
                "review_count": 140,
            }
        ]
    ).to_parquet(tmp_path / "aspect_summary.parquet", index=False)
    pd.DataFrame(
        [
            {
                "category": "Electronics",
                "canonical_aspect": "battery",
                "polarity": "neg",
                "review_id": "r1",
                "text": "Battery drains fast.",
            }
        ]
    ).to_parquet(tmp_path / "aspect_examples.parquet", index=False)
    pd.DataFrame(
        [
            {
                "topic_id": 0,
                "size": 50,
                "size_share": 1.0,
                "top_10_keywords": "battery, charge",
            }
        ]
    ).to_parquet(tmp_path / "topic_summary.parquet", index=False)
    pd.DataFrame(
        [
            {
                "topic_id": 0,
                "review_id": "r1",
                "category": "Electronics",
                "reassigned": False,
                "text": "Battery drains fast.",
            }
        ]
    ).to_parquet(tmp_path / "topic_examples.parquet", index=False)
    (tmp_path / "models_summary.json").write_text(
        json.dumps(
            {
                "sentiment": {
                    "comparison_test": {"first_macro_f1": 0.69, "source_file": "a.json"},
                    "distilbert_test": {
                        "macro_f1": 0.72,
                        "macro_f1_ci_lower": 0.71,
                        "macro_f1_ci_upper": 0.73,
                        "source_file": "b.json",
                    },
                    "distilbert_confusion_matrix_test": {
                        "labels": ["neg", "neu", "pos"],
                        "matrix": [[10, 1, 1], [1, 5, 1], [1, 1, 20]],
                    },
                },
                "absa": {},
                "ner": {},
                "api": {
                    "benchmark": {
                        "hardware": "stub",
                        "limitations": "stub",
                        "runs": [{"device": "cpu", "analyze_p50_ms": 10.0}],
                    }
                },
                "superseded": [],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CFIP_DASHBOARD_DATA_DIR", str(tmp_path))
    abs_page = str(Path(__file__).resolve().parents[1] / page_path)
    at = AppTest.from_file(abs_page, default_timeout=15)
    at.run()
    assert not at.exception
