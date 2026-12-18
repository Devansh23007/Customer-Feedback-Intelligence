"""Synthetic-only tests for topic sampling, caching, reporting, and assignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cfip.models.topics import (
    assign_review_to_topic,
    create_topic_review_sample,
    input_ids_hash,
    load_or_create_embeddings,
    run_topics,
    sample_negative_reviews,
)

CATEGORIES = ["Electronics", "Home_and_Kitchen", "Beauty_and_Personal_Care"]


def _sentiment_rows(split: str) -> pd.DataFrame:
    rows = []
    for category in CATEGORIES:
        for index in range(4):
            rows.append(
                {
                    "review_id": f"{split}-{category}-{index}",
                    "category": category,
                    "text": f"{category} negative review number {index} has enough words here.",
                    "label": "neg",
                    "split": split,
                }
            )
    rows.extend(
        [
            {
                "review_id": f"{split}-positive",
                "category": CATEGORIES[0],
                "text": "This positive review is long enough to pass the token check.",
                "label": "pos",
                "split": split,
            },
            {
                "review_id": f"{split}-short",
                "category": CATEGORIES[1],
                "text": "bad item",
                "label": "neg",
                "split": split,
            },
            {
                "review_id": f"{split}-test",
                "category": CATEGORIES[2],
                "text": "A negative test review must never enter topic selection.",
                "label": "neg",
                "split": "test",
            },
        ]
    )
    return pd.DataFrame(rows)


def test_negative_sampling_is_balanced_seeded_and_train_val_only() -> None:
    train, val = _sentiment_rows("train"), _sentiment_rows("val")
    args = {
        "categories": CATEGORIES,
        "max_reviews": 9,
        "min_tokens": 5,
        "seed": 21,
    }

    first, counts = sample_negative_reviews(train, val, **args)
    repeated, _ = sample_negative_reviews(train, val, **args)

    assert first["review_id"].tolist() == repeated["review_id"].tolist()
    assert first["category"].value_counts().to_dict() == {category: 3 for category in CATEGORIES}
    assert set(first["label"]) == {"neg"}
    assert set(first["split"]).issubset({"train", "val"})
    assert all(len(text.split()) >= 5 for text in first["text"])
    assert counts["sampled_count"].sum() == 9
    assert not first["review_id"].str.endswith("-test").any()


class _StubEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        self.calls += 1
        return np.asarray([[len(text), len(text) % 7, 1] for text in sentences], dtype=np.float32)


def test_embedding_cache_reuses_hash_addressed_vectors(tmp_path: Path) -> None:
    reviews = _sentiment_rows("train").head(4)[["review_id", "text"]]
    embedder = _StubEmbedder()

    first, cache_path, reused = load_or_create_embeddings(
        reviews, embedder=embedder, cache_dir=tmp_path, batch_size=2
    )
    second, same_path, reused_again = load_or_create_embeddings(
        reviews, embedder=embedder, cache_dir=tmp_path, batch_size=2
    )

    assert cache_path == same_path
    assert cache_path.name.endswith(f"{input_ids_hash(reviews['review_id'].tolist())}.npz")
    assert first.shape == (4, 3)
    assert np.array_equal(first, second)
    assert not reused and reused_again
    assert embedder.calls == 2


class _StubTopicModel:
    def __init__(self, min_topic_size: int, seed: int) -> None:
        self.min_topic_size = min_topic_size
        self.seed = seed

    def fit_transform(self, texts: list[str], embeddings: np.ndarray) -> tuple[list[int], None]:
        self.texts = texts
        self.topic_ids = [(-1 if index % 3 == 0 else index % 2) for index in range(len(texts))]
        return self.topic_ids, None

    def get_topic(self, topic_id: int) -> list[tuple[str, float]]:
        if topic_id == -1:
            return []
        return [(f"topic{topic_id}_word{index}", 1.0) for index in range(10)]

    def get_representative_docs(self, topic_id: int) -> list[str]:
        return [
            text
            for text, assigned in zip(self.texts, self.topic_ids, strict=True)
            if assigned == topic_id
        ][:5]

    def transform(self, texts: list[str]) -> tuple[list[int], None]:
        return [1 for _ in texts], None


def _pipeline_config(tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "data"
    outputs = tmp_path / "insights"
    train_path, val_path = data / "train.parquet", data / "val.parquet"
    data.mkdir()
    _sentiment_rows("train").to_parquet(train_path, index=False)
    _sentiment_rows("val").to_parquet(val_path, index=False)
    return {
        "seed": 13,
        "sampling": {"categories": CATEGORIES, "max_reviews": 12, "min_tokens": 5},
        "embedding": {"batch_size": 3},
        "model": {
            "embedding_model": "stub",
            "device": "cpu",
            "min_topic_size": 2,
            "n_neighbors": 3,
            "n_components": 2,
            "target_topic_count": 2,
        },
        "diagnostics": {"min_topic_sizes": [2, 3]},
        "reporting": {"top_n_words": 10, "representative_review_count": 5},
        "data": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "embedding_cache_dir": str(outputs),
        },
        "output": {
            "assignments_path": str(outputs / "topics.parquet"),
            "summary_path": str(outputs / "topic_summary.csv"),
            "grid_path": str(outputs / "topic_grid.csv"),
            "metrics_path": str(outputs / "topic_metrics.json"),
            "review_sample_path": str(outputs / "topic_review_sample.csv"),
        },
    }


def test_pipeline_schemas_and_cache_reuse_with_stub_models(tmp_path: Path) -> None:
    embedder = _StubEmbedder()
    config = _pipeline_config(tmp_path)

    first = run_topics(
        config,
        embedder=embedder,
        topic_model_factory=lambda min_topic_size, seed: _StubTopicModel(min_topic_size, seed),
    )
    second = run_topics(
        config,
        embedder=embedder,
        topic_model_factory=lambda min_topic_size, seed: _StubTopicModel(min_topic_size, seed),
    )

    assert list(first["assignments"].columns) == [
        "review_id",
        "category",
        "topic_id_raw",
        "topic_id",
        "reassigned",
    ]
    assert {
        "topic_id",
        "size",
        "size_share",
        "top_10_keywords",
        "representative_review_ids",
    }.issubset(first["summary"].columns)
    assert len(first["grid"]) == 2
    assert first["metrics"]["embedding_cache_reused"] is False
    assert second["metrics"]["embedding_cache_reused"] is True
    assert embedder.calls == 4
    assert Path(config["output"]["assignments_path"]).is_file()
    assert Path(config["output"]["summary_path"]).is_file()
    assert Path(config["output"]["grid_path"]).is_file()


def test_topic_review_sample_has_ten_blind_rows_for_each_largest_topic() -> None:
    review_rows = []
    assignment_rows = []
    for topic_id in [-1, *range(20)]:
        for index in range(12):
            review_id = f"r-{topic_id}-{index}"
            review_rows.append(
                {
                    "review_id": review_id,
                    "category": CATEGORIES[index % len(CATEGORIES)],
                    "text": "review text",
                }
            )
            assignment_rows.append(
                {
                    "review_id": review_id,
                    "category": CATEGORIES[index % len(CATEGORIES)],
                    "topic_id": topic_id,
                }
            )

    sample = create_topic_review_sample(
        pd.DataFrame(assignment_rows),
        pd.DataFrame(review_rows),
        largest_topic_count=20,
        sample_per_topic=10,
        seed=7,
    )

    assert len(sample) == 200
    assert sample.groupby("topic_id").size().to_dict() == {topic_id: 10 for topic_id in range(20)}
    assert sample["human_label"].eq("").all()
    assert "keywords" not in sample.columns
    assert -1 not in set(sample["topic_id"])


def test_new_review_assignment_uses_bertopic_transform() -> None:
    assert assign_review_to_topic("A new review", _StubTopicModel(2, 42)) == 1


def test_vectorizer_and_outlier_reduction(tmp_path: Path) -> None:
    from cfip.models.topics import _apply_outlier_reduction, _build_vectorizer

    vectorizer = _build_vectorizer(min_df=2, extra_stopwords=["product", "amazon"])
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.min_df == 2
    assert "product" in vectorizer.stop_words
    assert "the" in vectorizer.stop_words

    class _OutlierStub(_StubTopicModel):
        def reduce_outliers(
            self,
            documents: list[str],
            topics: list[int],
            *,
            strategy: str,
            embeddings: Any,
            threshold: float,
        ) -> list[int]:
            assert strategy == "embeddings"
            assert threshold == 0.25
            return [1 if t == -1 else t for t in topics]

    stub = _OutlierStub(2, 42)
    reduced = _apply_outlier_reduction(
        stub,
        ["a", "b", "c"],
        [-1, 0, -1],
        np.zeros((3, 4), dtype=np.float32),
        reduce_outliers=True,
        threshold=0.25,
        min_df=1,
        extra_stopwords=[],
    )
    assert reduced == [1, 0, 1]
