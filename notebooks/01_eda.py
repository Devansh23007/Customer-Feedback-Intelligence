# %%
"""Exploratory data analysis for the Phase 1B sentiment dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from cfip.utils.config import load_yaml
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
LABELS = ["neg", "neu", "pos"]


# %%
def _informative_log_odds(
    matrix: Any,
    terms: np.ndarray,
    labels: pd.Series,
    *,
    prior_strength: float,
    top_n: int,
) -> dict[str, list[tuple[str, float]]]:
    """Rank terms by class-vs-rest informative Dirichlet log-odds z-score."""
    frequencies = matrix.sum(axis=0).A1.astype(float)
    prior = prior_strength * frequencies / frequencies.sum()
    output = {}
    for label in LABELS:
        class_counts = matrix[labels.eq(label).to_numpy()].sum(axis=0).A1.astype(float)
        other_counts = frequencies - class_counts
        class_total = class_counts.sum()
        other_total = other_counts.sum()
        log_odds = np.log((class_counts + prior) / (class_total + prior.sum()))
        log_odds -= np.log((other_counts + prior) / (other_total + prior.sum()))
        variance = 1 / (class_counts + prior) + 1 / (other_counts + prior)
        z_scores = log_odds / np.sqrt(variance)
        indices = np.argsort(z_scores)[::-1][:top_n]
        output[label] = [(str(terms[i]), float(z_scores[i])) for i in indices]
    return output


def _table_text(frame: pd.DataFrame) -> str:
    """Render a table without padded trailing spaces in the report."""
    return "\n".join(line.rstrip() for line in frame.to_string().splitlines())


def _near_duplicate_rate(
    frame: pd.DataFrame,
    *,
    sample_size: int,
    similarity_threshold: float,
    char_ngram_range: tuple[int, int],
    seed: int,
) -> tuple[int, int, float]:
    """Estimate near-duplicate prevalence with char n-gram neighbors in a seeded sample."""
    sample = frame.loc[frame["text"].notna(), ["text"]].sample(
        n=min(sample_size, frame["text"].notna().sum()), random_state=seed
    )
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=char_ngram_range, min_df=1)
    features = vectorizer.fit_transform(sample["text"].astype(str))
    neighbors = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute").fit(features)
    distances, _indices = neighbors.kneighbors(features)
    matches = int((1.0 - distances[:, 1] >= similarity_threshold).sum())
    return matches, len(sample), matches / len(sample) if len(sample) else 0.0


def run_eda(config_path: str | Path = "configs/eda.yaml") -> dict[str, Any]:
    """Create configured Phase 1B figures and real-data findings."""
    config = load_yaml(config_path)
    set_seed(int(config["seed"]))
    data = config["data"]
    output = config["output"]
    analysis = config["analysis"]
    frame = pd.read_parquet(
        data["cleaned_path"],
        columns=["review_id", "source", "category", "text", "rating", "timestamp", "label"],
    )
    splits = pd.concat(
        [
            pd.read_parquet(data[f"{name}_path"], columns=["review_id", "split"])
            for name in ("train", "val", "test")
        ],
        ignore_index=True,
    )
    frame = frame.merge(splits, on="review_id", how="left", validate="one_to_one")
    LOGGER.info("Loaded and joined %s cleaned records", len(frame))
    labeled = frame.loc[frame["source"].eq("amazon") & frame["label"].isin(LABELS)].copy()
    labeled["char_length"] = labeled["text"].astype(str).str.len()
    labeled["token_length"] = labeled["text"].astype(str).str.split().str.len()
    figure_dir = Path(output["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)

    balance = labeled.groupby(["category", "split", "label"]).size().unstack(fill_value=0)
    shares = balance.div(balance.sum(axis=1), axis=0)
    ax = shares.reindex(columns=LABELS, fill_value=0).plot(
        kind="bar", stacked=True, figsize=(14, 7)
    )
    ax.set(
        title="Amazon label balance by category and split", ylabel="Share", xlabel="Category, split"
    )
    ax.legend(title="Rating-derived label")
    plt.tight_layout()
    plt.savefig(figure_dir / "class_balance_category_split.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, column, title in zip(
        axes,
        ("char_length", "token_length"),
        ("Characters by label", "Tokens by label"),
        strict=True,
    ):
        arrays = [labeled.loc[labeled["label"].eq(label), column].to_numpy() for label in LABELS]
        axis.boxplot(arrays, tick_labels=LABELS, showfliers=False)
        axis.set(title=title, ylabel="Length")
    fig.tight_layout()
    fig.savefig(figure_dir / "text_length_by_class.png", dpi=160)
    plt.close(fig)

    count_vectorizer = CountVectorizer(
        ngram_range=(1, 2),
        min_df=int(analysis["log_odds_min_document_frequency"]),
        max_features=int(analysis["log_odds_max_features"]),
        stop_words="english",
    )
    counts = count_vectorizer.fit_transform(labeled["text"].astype(str))
    LOGGER.info("Computed log-odds vocabulary with %s terms", counts.shape[1])
    ranked_terms = _informative_log_odds(
        counts,
        count_vectorizer.get_feature_names_out(),
        labeled["label"],
        prior_strength=float(analysis["log_odds_prior_strength"]),
        top_n=max(
            int(analysis["top_terms_per_class"]),
            int(analysis["negative_terms_for_rating_audit"]),
        ),
    )
    fig, axes = plt.subplots(1, len(LABELS), figsize=(18, 7))
    for axis, label in zip(axes, LABELS, strict=True):
        ranked = ranked_terms[label][: int(analysis["top_terms_per_class"])]
        axis.barh(
            [term for term, _score in reversed(ranked)],
            [score for _term, score in reversed(ranked)],
        )
        axis.set(title=f"Log-odds: {label}", xlabel="Informative log-odds z-score")
    fig.tight_layout()
    fig.savefig(figure_dir / "discriminative_log_odds.png", dpi=160)
    plt.close(fig)

    negative_terms = [term for term, _score in ranked_terms["neg"]][
        : int(analysis["negative_terms_for_rating_audit"])
    ]
    all_terms = count_vectorizer.get_feature_names_out()
    negative_indices = [int(np.where(all_terms == term)[0][0]) for term in negative_terms]
    high_rating_minimum = int(analysis["high_rating_minimum"])
    high_rated = labeled["rating"].ge(high_rating_minimum).to_numpy()
    keyword_disagreement = int((counts[high_rated][:, negative_indices].getnnz(axis=1) > 0).sum())
    high_rated_count = int(high_rated.sum())
    disagreement_share = keyword_disagreement / high_rated_count if high_rated_count else 0.0

    text_norm = (
        frame["text"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    duplicate_share = float(text_norm.duplicated(keep=False).mean())
    near_count, near_sample, near_share = _near_duplicate_rate(
        frame,
        sample_size=int(analysis["near_duplicate_sample_size"]),
        similarity_threshold=float(analysis["near_duplicate_similarity_threshold"]),
        char_ngram_range=tuple(int(value) for value in analysis["near_duplicate_char_ngram_range"]),
        seed=int(config["seed"]),
    )
    LOGGER.info("Completed near-duplicate estimate on %s rows", near_sample)
    emptyish_max_tokens = int(analysis["emptyish_max_tokens"])
    emptyish = int(frame["text"].astype(str).str.split().str.len().le(emptyish_max_tokens).sum())
    emptyish_share = emptyish / len(frame)

    amazon = frame.loc[frame["source"].eq("amazon")].copy()
    amazon["year"] = pd.to_datetime(amazon["timestamp"], errors="coerce").dt.year
    rating_year = amazon.groupby(["year", "rating"]).size().unstack(fill_value=0)
    ax = rating_year.plot(kind="line", figsize=(12, 6), marker=".")
    ax.set(title="Amazon ratings over time", xlabel="Year", ylabel="Review count")
    plt.tight_layout()
    plt.savefig(figure_dir / "rating_distribution_over_time.png", dpi=160)
    plt.close()

    source_category = frame.groupby(["source", "category"]).size().sort_values(ascending=False)
    ax = source_category.plot(kind="bar", figsize=(13, 6))
    ax.set(title="Category and source skew", xlabel="Source, category", ylabel="Review count")
    plt.tight_layout()
    plt.savefig(figure_dir / "category_skew.png", dpi=160)
    plt.close()

    class_table = _table_text(balance)
    source_category_table = _table_text(source_category.rename("rows").to_frame())
    character_summary = _table_text(labeled.groupby("label")["char_length"].describe().round(2))
    token_summary = _table_text(labeled.groupby("label")["token_length"].describe().round(2))
    rating_year_table = _table_text(rating_year)
    top_terms_table = "\n".join(
        "| "
        + label
        + " | "
        + ", ".join(
            term for term, _score in ranked_terms[label][: int(analysis["top_terms_per_class"])]
        )
        + " |"
        for label in LABELS
    )
    findings = f"""# Phase 1B EDA findings

## Dataset scope

- Cleaned records: {len(frame):,}.
- Amazon rating-labeled records used for sentiment EDA: {len(labeled):,}.
- Label eligibility follows the audit: only Amazon rating-derived labels are included.
- Source/category counts:

```
{source_category_table}
```

## Label balance by category and split

```
{class_table}
```

## Text lengths

- Character length by label:
```
{character_summary}
```
- Token length by label:
```
{token_summary}
```

## Discriminative n-grams

Informative Dirichlet log-odds (z-score), not raw frequency:

| Label | Top terms |
|---|---|
{top_terms_table}

## Label-noise proxy

Among {high_rated_count:,} Amazon reviews rated {high_rating_minimum} or higher,
{keyword_disagreement:,}
({disagreement_share:.2%}) contain at least one of the {len(negative_terms)} strongest
negative-class log-odds terms. This is a keyword review-prioritization proxy, not a
human-verified disagreement rate.

## Duplicates and short text

- Exact normalized-text duplicates (case/whitespace normalized): {duplicate_share:.2%}.
- Near-duplicate estimate: {near_count:,}/{near_sample:,} seeded sample rows have a nearest
  character 4-5-gram TF-IDF neighbor at cosine similarity >=
  {analysis["near_duplicate_similarity_threshold"]};
  estimated sample share {near_share:.2%}.
- Empty-ish text ({emptyish_max_tokens} or fewer tokens): {emptyish:,}/{len(frame):,}
  ({emptyish_share:.2%}).

## Rating distribution over time

```
{rating_year_table}
```

## Figures

See docs/figures/class_balance_category_split.png, text_length_by_class.png,
discriminative_log_odds.png, rating_distribution_over_time.png, and category_skew.png.
"""
    Path(output["findings_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(output["findings_path"]).write_text(findings, encoding="utf-8")
    stats = {
        "cleaned_rows": len(frame),
        "labeled_amazon_rows": len(labeled),
        "keyword_disagreement_count": keyword_disagreement,
        "keyword_disagreement_share": disagreement_share,
        "exact_duplicate_share": duplicate_share,
        "near_duplicate_sample_share": near_share,
        "emptyish_share": emptyish_share,
        "class_balance": balance,
        "ranked_terms": ranked_terms,
    }
    LOGGER.info(
        "Wrote Phase 1B figures to %s and findings to %s", figure_dir, output["findings_path"]
    )
    return stats


# %%
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_eda()
