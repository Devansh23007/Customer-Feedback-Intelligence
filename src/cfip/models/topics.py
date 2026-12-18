"""Fit and inspect a seeded BERTopic model on negative TRAIN/VAL reviews."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.io import atomic_write, write_csv_atomic, write_parquet_atomic
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


class TextEmbedder(Protocol):
    """Interface implemented by SentenceTransformer and synthetic test doubles."""

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


def sample_negative_reviews(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    *,
    categories: list[str],
    max_reviews: int,
    min_tokens: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample negative TRAIN/VAL rows evenly across categories where possible."""
    required = {"review_id", "category", "text", "label", "split"}
    for name, frame in (("train", train_frame), ("val", val_frame)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Topic {name} input missing columns: {', '.join(sorted(missing))}")
    if not categories or len(categories) != len(set(categories)):
        raise ValueError("Topic categories must be a non-empty list of unique values")
    if max_reviews < 1 or min_tokens < 1:
        raise ValueError("Topic max_reviews and min_tokens must be positive")

    eligible_parts: list[pd.DataFrame] = []
    for frame, expected_split in ((train_frame, "train"), (val_frame, "val")):
        part = frame.loc[
            frame["split"].eq(expected_split)
            & frame["label"].eq("neg")
            & frame["category"].isin(categories)
        ].copy()
        part["text"] = part["text"].fillna("").astype(str)
        lengths = part["text"].str.split().str.len()
        eligible_parts.append(part.loc[lengths.ge(min_tokens)])
    candidates = pd.concat(eligible_parts, ignore_index=True)
    if candidates["review_id"].duplicated().any():
        raise ValueError("Topic TRAIN and VAL inputs contain duplicate review_id values")

    rng = np.random.default_rng(seed)
    budget = min(max_reviews, len(candidates))
    category_order = [categories[index] for index in rng.permutation(len(categories))]
    available = {
        category: candidates.index[candidates["category"].eq(category)].tolist()
        for category in categories
    }
    selected: list[int] = []
    while len(selected) < budget:
        progressed = False
        for category in category_order:
            remaining = available[category]
            if not remaining:
                continue
            position = int(rng.integers(len(remaining)))
            selected.append(int(remaining.pop(position)))
            progressed = True
            if len(selected) == budget:
                break
        if not progressed:
            break

    sample = candidates.loc[selected].reset_index(drop=True)
    counts = pd.DataFrame(
        [
            {
                "category": category,
                "eligible_count": int(candidates["category"].eq(category).sum()),
                "sampled_count": int(sample["category"].eq(category).sum()),
            }
            for category in categories
        ],
        columns=["category", "eligible_count", "sampled_count"],
    )
    return sample, counts


def input_ids_hash(review_ids: list[str]) -> str:
    """Hash ordered review IDs so cached vectors remain aligned with the sample."""
    payload = json.dumps(review_ids, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _encode_in_batches(texts: list[str], *, embedder: TextEmbedder, batch_size: int) -> np.ndarray:
    """Encode text batches into a two-dimensional float array."""
    if batch_size < 1:
        raise ValueError("Embedding batch_size must be positive")
    batches = [
        np.asarray(
            embedder.encode(
                texts[start : start + batch_size],
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )
        for start in range(0, len(texts), batch_size)
    ]
    if not batches:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(batches, axis=0)


def load_or_create_embeddings(
    reviews: pd.DataFrame,
    *,
    embedder: TextEmbedder,
    cache_dir: str | Path,
    batch_size: int,
) -> tuple[np.ndarray, Path, bool]:
    """Read cached embeddings by ordered ID hash, or encode and atomically cache them."""
    review_ids = reviews["review_id"].astype(str).tolist()
    ids_hash = input_ids_hash(review_ids)
    cache_path = Path(cache_dir) / f"topic_embeddings_{ids_hash}.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            cached_ids = cache["review_ids"].astype(str).tolist()
            embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
            cached_hash = str(cache["input_ids_hash"].item())
        if cached_hash == ids_hash and cached_ids == review_ids and len(embeddings) == len(reviews):
            LOGGER.info("Reusing topic embedding cache %s", cache_path)
            return embeddings, cache_path, True

    embeddings = _encode_in_batches(
        reviews["text"].astype(str).tolist(), embedder=embedder, batch_size=batch_size
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(reviews):
        raise ValueError("Embedder returned an invalid embedding matrix shape")

    def write_cache(temporary: Path) -> None:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                input_ids_hash=np.asarray(ids_hash),
                review_ids=np.asarray(review_ids, dtype=str),
                embeddings=embeddings,
            )

    atomic_write(cache_path, write_cache)
    return embeddings, cache_path, False


def _build_vectorizer(*, min_df: int = 5, extra_stopwords: list[str] | None = None) -> Any:
    """Build c-TF-IDF CountVectorizer with English + domain stopwords and (1, 2)-grams."""
    text_module = importlib.import_module("sklearn.feature_extraction.text")
    stop_words = sorted(set(text_module.ENGLISH_STOP_WORDS) | set(extra_stopwords or ()))
    return text_module.CountVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 2),
        min_df=min_df,
    )


def _new_topic_model(
    *,
    embedder: TextEmbedder,
    min_topic_size: int,
    n_neighbors: int,
    n_components: int,
    target_topic_count: int | None,
    seed: int,
    min_df: int = 5,
    extra_stopwords: list[str] | None = None,
) -> Any:
    """Create a seeded UMAP, HDBSCAN, CountVectorizer, and BERTopic stack."""
    bertopic_module = importlib.import_module("bertopic")
    hdbscan_module = importlib.import_module("hdbscan")
    umap_module = importlib.import_module("umap")
    umap_model = umap_module.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric="cosine",
        random_state=seed,
        transform_seed=seed,
    )
    hdbscan_model = hdbscan_module.HDBSCAN(
        min_cluster_size=min_topic_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
        core_dist_n_jobs=1,
    )
    vectorizer_model = _build_vectorizer(min_df=min_df, extra_stopwords=extra_stopwords)
    return bertopic_module.BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        nr_topics=target_topic_count,
        calculate_probabilities=False,
        verbose=False,
    )


def topic_diversity(topic_model: Any, topic_ids: list[int], *, top_n: int) -> float:
    """Return the fraction of unique words among all top topic words."""
    words = [
        str(word)
        for topic_id in sorted(set(topic_ids))
        if topic_id != -1
        for word, _ in (topic_model.get_topic(topic_id) or [])[:top_n]
    ]
    return len(set(words)) / len(words) if words else 0.0


def outlier_share(topic_ids: list[int]) -> float:
    """Return the fraction of assigned reviews in BERTopic's outlier topic -1."""
    return sum(topic_id == -1 for topic_id in topic_ids) / len(topic_ids) if topic_ids else 0.0


def _representative_review_ids(
    topic_model: Any,
    topic_id: int,
    topic_reviews: pd.DataFrame,
    *,
    limit: int,
) -> list[str]:
    """Map BERTopic representative texts back to source review IDs."""
    if topic_id == -1:
        return []
    representative_texts = topic_model.get_representative_docs(topic_id) or []
    text_ids: dict[str, list[str]] = defaultdict(list)
    for row in topic_reviews.itertuples(index=False):
        text_ids[str(row.text)].append(str(row.review_id))
    selected: list[str] = []
    for text in representative_texts:
        for review_id in text_ids.get(str(text), []):
            if review_id not in selected:
                selected.append(review_id)
                break
        if len(selected) == limit:
            break
    return selected


def summarize_topics(
    reviews: pd.DataFrame,
    topic_ids: list[int],
    topic_model: Any,
    *,
    categories: list[str],
    top_n_words: int,
    representative_count: int,
) -> pd.DataFrame:
    """Build one topic row with size, category counts, keywords, and representative IDs."""
    if len(reviews) != len(topic_ids):
        raise ValueError("Topic assignments must align one-to-one with reviews")
    assigned = reviews[["review_id", "category", "text"]].copy()
    assigned["topic_id"] = topic_ids
    all_categories = categories
    total = len(assigned)
    rows: list[dict[str, Any]] = []
    for topic_id in sorted(set(topic_ids)):
        topic_reviews = assigned.loc[assigned["topic_id"].eq(topic_id)]
        keywords = [word for word, _ in (topic_model.get_topic(topic_id) or [])[:top_n_words]]
        row: dict[str, Any] = {
            "topic_id": int(topic_id),
            "size": len(topic_reviews),
            "size_share": len(topic_reviews) / total if total else 0.0,
            "top_10_keywords": ", ".join(map(str, keywords)),
            "representative_review_ids": ", ".join(
                _representative_review_ids(
                    topic_model,
                    topic_id,
                    topic_reviews,
                    limit=representative_count,
                )
            ),
        }
        row.update(
            {
                f"category_{category}": int(topic_reviews["category"].eq(category).sum())
                for category in all_categories
            }
        )
        rows.append(row)
    columns = [
        "topic_id",
        "size",
        "size_share",
        *(f"category_{category}" for category in all_categories),
        "top_10_keywords",
        "representative_review_ids",
    ]
    return pd.DataFrame(rows, columns=columns)


def _compute_cv_coherence(
    topic_model: Any, texts: list[str], topic_ids: list[int], *, top_n_words: int
) -> float | None:
    """Compute c_v coherence when gensim imports successfully, otherwise log why skipped."""
    try:
        corpora = importlib.import_module("gensim.corpora")
        models = importlib.import_module("gensim.models")
    except (ImportError, ModuleNotFoundError) as exc:
        LOGGER.info("c_v coherence skipped: gensim is not installed (%s)", exc)
        return None
    tokenized = [text.lower().split() for text in texts]
    dictionary = corpora.Dictionary(tokenized)
    topics = [
        [str(word) for word, _ in (topic_model.get_topic(topic_id) or [])[:top_n_words]]
        for topic_id in sorted(set(topic_ids))
        if topic_id != -1
    ]
    topics = [[word for word in topic if word in dictionary.token2id] for topic in topics]
    topics = [topic for topic in topics if topic]
    if not topics:
        LOGGER.info("c_v coherence skipped: no non-outlier topics have vocabulary words")
        return None
    return float(
        models.CoherenceModel(
            topics=topics,
            texts=tokenized,
            dictionary=dictionary,
            coherence="c_v",
        ).get_coherence()
    )


def assign_review_to_topic(text: str, topic_model: Any) -> int:
    """Assign one new review using a fitted BERTopic model's transform method."""
    topic_ids, _ = topic_model.transform([text])
    if not topic_ids:
        raise ValueError("Topic model returned no assignment for the review")
    return int(topic_ids[0])


def create_topic_review_sample(
    assignments: pd.DataFrame,
    reviews: pd.DataFrame,
    *,
    largest_topic_count: int,
    sample_per_topic: int,
    seed: int,
) -> pd.DataFrame:
    """Sample review text from the largest topics without including topic keywords."""
    required_assignments = {"review_id", "topic_id"}
    required_reviews = {"review_id", "category", "text"}
    if required_assignments.difference(assignments.columns):
        raise ValueError("Topic assignments require review_id and topic_id columns")
    if required_reviews.difference(reviews.columns):
        raise ValueError("Review table requires review_id, category, and text columns")
    if largest_topic_count < 1 or sample_per_topic < 1:
        raise ValueError("Topic review sample sizes must be positive")
    joined = assignments[["review_id", "topic_id"]].merge(
        reviews[list(required_reviews)], on="review_id", how="inner"
    )
    sizes = joined.groupby("topic_id", sort=False).size().sort_values(ascending=False)
    selected_topics = sizes.loc[sizes.index != -1].head(largest_topic_count).index.tolist()
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for topic_id in selected_topics:
        topic_reviews = joined.loc[joined["topic_id"].eq(topic_id)]
        if len(topic_reviews) < sample_per_topic:
            raise ValueError(
                f"Topic {topic_id} has {len(topic_reviews)} reviews; "
                f"cannot sample {sample_per_topic} unique reviews"
            )
        choice = rng.choice(topic_reviews.index.to_numpy(), size=sample_per_topic, replace=False)
        part = topic_reviews.loc[choice, ["review_id", "category", "topic_id", "text"]].copy()
        part["human_label"] = ""
        parts.append(part)
    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["review_id", "category", "topic_id", "text", "human_label"])
    )


def _fit_one_model(
    reviews: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    embedder: TextEmbedder,
    model_config: dict[str, Any],
    topics_config: dict[str, Any] | None = None,
    seed: int,
) -> tuple[Any, list[int]]:
    """Fit BERTopic and return its model and aligned topic assignments."""
    topics_cfg = topics_config or {}
    raw_nr = model_config.get("target_topic_count")
    target_topic_count = int(raw_nr) if raw_nr is not None else None
    topic_model = _new_topic_model(
        embedder=embedder,
        min_topic_size=int(model_config["min_topic_size"]),
        n_neighbors=int(model_config["n_neighbors"]),
        n_components=int(model_config["n_components"]),
        target_topic_count=target_topic_count,
        seed=seed,
        min_df=int(topics_cfg.get("min_df", 5)),
        extra_stopwords=[str(word) for word in topics_cfg.get("extra_stopwords", [])],
    )
    topic_ids, _ = topic_model.fit_transform(reviews["text"].astype(str).tolist(), embeddings)
    return topic_model, [int(topic_id) for topic_id in topic_ids]


def _apply_outlier_reduction(
    topic_model: Any,
    texts: list[str],
    raw_topic_ids: list[int],
    embeddings: np.ndarray,
    *,
    reduce_outliers: bool,
    threshold: float,
    min_df: int,
    extra_stopwords: list[str],
) -> list[int]:
    """Reassign -1 outlier documents with BERTopic embeddings strategy when enabled."""
    if (
        not reduce_outliers
        or not hasattr(topic_model, "reduce_outliers")
        or -1 not in raw_topic_ids
    ):
        return list(raw_topic_ids)
    reduced = topic_model.reduce_outliers(
        texts,
        raw_topic_ids,
        strategy="embeddings",
        embeddings=embeddings,
        threshold=threshold,
    )
    updated_ids = [int(topic_id) for topic_id in reduced]
    if hasattr(topic_model, "update_topics"):
        topic_model.update_topics(
            texts,
            topics=updated_ids,
            vectorizer_model=_build_vectorizer(min_df=min_df, extra_stopwords=extra_stopwords),
        )
    return updated_ids


def _top_k_topics_keywords(
    summary: pd.DataFrame, *, top_topics: int = 5, top_words: int = 3
) -> str:
    """Summarize the top_words keywords for the largest non-outlier topics."""
    non_outlier = summary.loc[summary["topic_id"].ne(-1)].sort_values("size", ascending=False)
    items: list[str] = []
    for row in non_outlier.head(top_topics).itertuples(index=False):
        words = [word.strip() for word in str(row.top_10_keywords).split(",") if word.strip()]
        items.append(f"{int(row.topic_id)}: {', '.join(words[:top_words])}")
    return " | ".join(items)


def _write_json_atomic(path: str | Path, value: dict[str, Any]) -> None:
    """Write a JSON object atomically."""
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"

    def write_payload(temporary: Path) -> None:
        temporary.write_text(payload, encoding="utf-8")

    atomic_write(path, write_payload)


def run_topics(
    config: dict[str, Any],
    *,
    embedder: TextEmbedder | None = None,
    topic_model_factory: Any = None,
) -> dict[str, Any]:
    """Run configured sampling, embedding, BERTopic fitting, diagnostics, and writes."""
    run_started = time.perf_counter()
    if embedder is None:
        sentence_transformers = importlib.import_module("sentence_transformers")
        embedder = sentence_transformers.SentenceTransformer(
            config["model"]["embedding_model"], device=config["model"].get("device", "cpu")
        )
    train = pd.read_parquet(config["data"]["train_path"])
    val = pd.read_parquet(config["data"]["val_path"])
    sampling = config["sampling"]
    reviews, category_counts = sample_negative_reviews(
        train,
        val,
        categories=[str(category) for category in sampling["categories"]],
        max_reviews=int(sampling["max_reviews"]),
        min_tokens=int(sampling["min_tokens"]),
        seed=int(config["seed"]),
    )
    if reviews.empty:
        raise ValueError("No negative TRAIN/VAL reviews met the topic sampling criteria")
    for row in category_counts.itertuples(index=False):
        LOGGER.info(
            "Topic sample %s: eligible=%d sampled=%d",
            row.category,
            row.eligible_count,
            row.sampled_count,
        )

    embeddings, cache_path, cache_reused = load_or_create_embeddings(
        reviews,
        embedder=embedder,
        cache_dir=config["data"]["embedding_cache_dir"],
        batch_size=int(config["embedding"]["batch_size"]),
    )
    model_config = config["model"]
    topics_config = config.get("topics", {})
    reduce_outliers = bool(topics_config.get("reduce_outliers", True))
    outlier_threshold = float(topics_config.get("outlier_threshold", 0.3))
    min_df = int(topics_config.get("min_df", 5))
    extra_stopwords = [str(word) for word in topics_config.get("extra_stopwords", [])]
    texts = reviews["text"].astype(str).tolist()
    seed = int(config["seed"])
    if topic_model_factory is None:
        topic_model_factory = _fit_one_model

    def fit_with_params(
        min_topic_size: int, nr_topics: int | None
    ) -> tuple[Any, list[int], list[int]]:
        current_config = {
            **model_config,
            "min_topic_size": min_topic_size,
            "target_topic_count": nr_topics,
        }
        if topic_model_factory is _fit_one_model:
            model, raw_ids = topic_model_factory(
                reviews,
                embeddings,
                embedder=embedder,
                model_config=current_config,
                topics_config=topics_config,
                seed=seed,
            )
        else:
            model = topic_model_factory(min_topic_size=min_topic_size, seed=seed)
            ids, _ = model.fit_transform(texts, embeddings)
            raw_ids = [int(topic_id) for topic_id in ids]
        reduced_ids = _apply_outlier_reduction(
            model,
            texts,
            raw_ids,
            embeddings,
            reduce_outliers=reduce_outliers,
            threshold=outlier_threshold,
            min_df=min_df,
            extra_stopwords=extra_stopwords,
        )
        return model, raw_ids, reduced_ids

    main_nr_topics = (
        int(model_config["target_topic_count"])
        if model_config.get("target_topic_count") is not None
        else None
    )
    topic_model, raw_topic_ids, topic_ids = fit_with_params(
        int(model_config["min_topic_size"]), main_nr_topics
    )
    assignments = reviews[["review_id", "category"]].copy()
    assignments["topic_id_raw"] = raw_topic_ids
    assignments["topic_id"] = topic_ids
    assignments["reassigned"] = [
        raw_id == -1 and final_id != -1
        for raw_id, final_id in zip(raw_topic_ids, topic_ids, strict=True)
    ]
    summary = summarize_topics(
        reviews,
        topic_ids,
        topic_model,
        categories=[str(category) for category in sampling["categories"]],
        top_n_words=int(config["reporting"]["top_n_words"]),
        representative_count=int(config["reporting"]["representative_review_count"]),
    )
    total_words = sum(
        len((topic_model.get_topic(topic_id) or [])[: int(config["reporting"]["top_n_words"])])
        for topic_id in sorted(set(topic_ids))
        if topic_id != -1
    )
    outlier_before = outlier_share(raw_topic_ids)
    outlier_after = outlier_share(topic_ids)
    metrics: dict[str, Any] = {
        "sample_size": len(reviews),
        "category_counts": dict(
            zip(category_counts["category"], category_counts["sampled_count"], strict=True)
        ),
        "topic_count_excluding_outlier": len(set(topic_ids) - {-1}),
        "outlier_share_before": outlier_before,
        "outlier_share_after": outlier_after,
        "outlier_share": outlier_after,
        "topic_diversity": topic_diversity(
            topic_model, topic_ids, top_n=int(config["reporting"]["top_n_words"])
        ),
        "embedding_cache_path": str(cache_path),
        "embedding_cache_reused": cache_reused,
        "input_ids_hash": input_ids_hash(reviews["review_id"].astype(str).tolist()),
        "top_word_count": total_words,
    }
    metrics["cv_coherence"] = _compute_cv_coherence(
        topic_model,
        texts,
        topic_ids,
        top_n_words=int(config["reporting"]["top_n_words"]),
    )

    nr_topics_grid = config["diagnostics"].get("nr_topics_grid", [main_nr_topics])
    grid_rows: list[dict[str, Any]] = []
    for min_topic_size in config["diagnostics"]["min_topic_sizes"]:
        for nr_topics in nr_topics_grid:
            nr_val = int(nr_topics) if nr_topics is not None else None
            grid_model, grid_raw_ids, grid_topic_ids = fit_with_params(int(min_topic_size), nr_val)
            hdbscan_m = getattr(grid_model, "hdbscan_model", None)
            umap_m = getattr(grid_model, "umap_model", None)
            min_cluster_size = getattr(hdbscan_m, "min_cluster_size", int(min_topic_size))
            min_samples = getattr(hdbscan_m, "min_samples", None)
            umap_neighbors = getattr(umap_m, "n_neighbors", int(model_config["n_neighbors"]))
            umap_components = getattr(umap_m, "n_components", int(model_config["n_components"]))
            used_nr = getattr(grid_model, "nr_topics", nr_val)
            LOGGER.info(
                "Grid min_topic_size=%d nr_topics=%s -> "
                "HDBSCAN(min_cluster_size=%s, min_samples=%s) "
                "UMAP(n_neighbors=%s, n_components=%s, metric=cosine)",
                int(min_topic_size),
                used_nr,
                min_cluster_size,
                min_samples,
                umap_neighbors,
                umap_components,
            )
            grid_summary = summarize_topics(
                reviews,
                grid_topic_ids,
                grid_model,
                categories=[str(category) for category in sampling["categories"]],
                top_n_words=int(config["reporting"]["top_n_words"]),
                representative_count=int(config["reporting"]["representative_review_count"]),
            )
            grid_rows.append(
                {
                    "min_topic_size": int(min_topic_size),
                    "nr_topics": used_nr,
                    "min_cluster_size": min_cluster_size,
                    "min_samples": min_samples if min_samples is not None else min_cluster_size,
                    "umap_n_neighbors": umap_neighbors,
                    "umap_n_components": umap_components,
                    "topic_count_excluding_outlier": len(set(grid_topic_ids) - {-1}),
                    "outlier_share_before": outlier_share(grid_raw_ids),
                    "outlier_share_after": outlier_share(grid_topic_ids),
                    "topic_diversity": topic_diversity(
                        grid_model,
                        grid_topic_ids,
                        top_n=int(config["reporting"]["top_n_words"]),
                    ),
                    "top_5_topics_top_3_keywords": _top_k_topics_keywords(grid_summary),
                    "topic_keywords": json.dumps(
                        dict(
                            zip(
                                grid_summary["topic_id"],
                                grid_summary["top_10_keywords"],
                                strict=True,
                            )
                        )
                    ),
                    "representative_review_ids": json.dumps(
                        dict(
                            zip(
                                grid_summary["topic_id"],
                                grid_summary["representative_review_ids"],
                                strict=True,
                            )
                        )
                    ),
                }
            )

    metrics["wall_time_seconds"] = time.perf_counter() - run_started
    outputs = config["output"]
    write_parquet_atomic(assignments, outputs["assignments_path"], index=False)
    write_csv_atomic(summary, outputs["summary_path"], index=False)
    write_csv_atomic(pd.DataFrame(grid_rows), outputs["grid_path"], index=False)
    _write_json_atomic(outputs["metrics_path"], metrics)
    LOGGER.info(
        "Topic model complete: sample=%d topics=%d "
        "outlier_before=%.4f outlier_after=%.4f diversity=%.4f",
        len(reviews),
        metrics["topic_count_excluding_outlier"],
        outlier_before,
        outlier_after,
        metrics["topic_diversity"],
    )
    return {
        "assignments": assignments,
        "summary": summary,
        "grid": pd.DataFrame(grid_rows),
        "metrics": metrics,
    }


def main() -> None:
    """Run negative-review topic modeling from the configured TRAIN and VAL inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/topics.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    set_seed(int(config["seed"]))
    run_topics(config)


if __name__ == "__main__":
    main()
