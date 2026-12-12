"""Normalize extracted aspect strings and cluster similar observed terms."""

from __future__ import annotations

import argparse
import importlib
import logging
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from cfip.utils.config import add_config_arguments, load_yaml
from cfip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)
DETERMINER_PREFIX = re.compile(r"^(?:the|a|an)\s+", flags=re.IGNORECASE)


class Embedder(Protocol):
    """Small interface for sentence embedding implementations and tests."""

    def encode(self, sentences: list[str]) -> Any: ...


def normalize_term(term: str, *, nlp: Any = None) -> str:
    """Lowercase, optionally lemmatize, and remove a leading determiner."""
    value = term.strip().lower()
    if nlp is not None:
        value = " ".join(token.lemma_.lower() for token in nlp(value) if not token.is_space).strip()
    value = DETERMINER_PREFIX.sub("", value)
    return re.sub(r"\s+", " ", value).strip()


def cluster_embeddings(
    terms: list[str], embeddings: np.ndarray, *, distance_threshold: float
) -> dict[str, str]:
    """Join terms within cosine distance; choose the most frequent observed string as canonical."""
    if len(terms) != len(embeddings):
        raise ValueError("terms and embeddings must have equal lengths")
    if not 0 <= distance_threshold <= 2:
        raise ValueError("distance_threshold must be between 0 and 2")
    unique_terms = list(dict.fromkeys(terms))
    if len(unique_terms) <= 1:
        return {term: term for term in unique_terms}
    first_index = {term: terms.index(term) for term in unique_terms}
    vectors = np.asarray([embeddings[first_index[term]] for term in unique_terms], dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    normalized = np.divide(
        vectors, norms[:, None], out=np.zeros_like(vectors), where=norms[:, None] != 0
    )
    distances = 1 - normalized @ normalized.T
    parents = list(range(len(unique_terms)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left in range(len(unique_terms)):
        for right in range(left + 1, len(unique_terms)):
            if float(distances[left, right]) <= distance_threshold:
                parents[find(right)] = find(left)
    groups: dict[int, list[str]] = {}
    for index, term in enumerate(unique_terms):
        groups.setdefault(find(index), []).append(term)
    counts = pd.Series(terms).value_counts().to_dict()
    mapping: dict[str, str] = {}
    for members in groups.values():
        canonical = sorted(members, key=lambda item: (-int(counts[item]), item))[0]
        mapping.update({member: canonical for member in members})
    return mapping


def normalize_frame(
    frame: pd.DataFrame,
    *,
    embedder: Embedder,
    distance_threshold: float,
    nlp: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize terms, cluster near-synonyms, and build reviewable cluster rows."""
    required = {"term", "review_id", "category", "polarity", "confidence"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Aspect input missing columns: {', '.join(sorted(missing))}")
    result = (
        frame.sort_values("confidence", ascending=False, kind="stable")
        .drop_duplicates(["review_id", "term"], keep="first")
        .reset_index(drop=True)
        .copy()
    )
    result["normalized_term"] = (
        result["term"].astype(str).map(lambda value: normalize_term(value, nlp=nlp))
    )
    terms = result["normalized_term"].tolist()
    embeddings = np.asarray(embedder.encode(terms), dtype=float)
    mapping = cluster_embeddings(terms, embeddings, distance_threshold=distance_threshold)
    result["canonical_aspect"] = result["normalized_term"].map(mapping)
    cluster_rows = []
    for canonical, group in result.groupby("canonical_aspect", sort=True):
        members = sorted(group["normalized_term"].unique())
        cluster_rows.append(
            {"canonical_aspect": canonical, "members": ", ".join(members), "counts": len(group)}
        )
    return result, pd.DataFrame(cluster_rows, columns=["canonical_aspect", "members", "counts"])


def _load_nlp(model_name: str) -> Any:
    """Load spaCy without parser/NER; absent model yields a logged lowercase-only fallback."""
    try:
        spacy = importlib.import_module("spacy")
        return spacy.load(model_name, disable=["parser", "ner"])
    except (ImportError, OSError):
        LOGGER.warning("spaCy model %s unavailable; lemmatization skipped", model_name)
        return None


def normalize_file(
    config: dict[str, Any], *, embedder: Embedder | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load configured aspects, normalize/cluster, and write the two review artifacts."""
    set_seed(int(config["seed"]))
    nlp = _load_nlp(str(config["normalization"]["spacy_model"]))
    if embedder is None:
        sentence_transformers = importlib.import_module("sentence_transformers")
        embedder = sentence_transformers.SentenceTransformer(
            config["normalization"]["embedding_model"]
        )
    frame = pd.read_parquet(config["data"]["input_path"])
    normalized, clusters = normalize_frame(
        frame,
        embedder=embedder,
        nlp=nlp,
        distance_threshold=float(config["normalization"]["distance_threshold"]),
    )
    output_path = Path(config["data"]["output_path"])
    clusters_path = Path(config["data"]["clusters_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clusters_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_parquet(output_path, index=False)
    clusters.to_csv(clusters_path, index=False)
    return normalized, clusters


def main() -> None:
    """Normalize and cluster extracted aspect terms from a configured parquet."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, default_config="configs/aspect_normalization.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_yaml(args.config)
    if args.override:
        from cfip.models.transformer import apply_overrides

        config = apply_overrides(config, args.override)
    normalize_file(config)


if __name__ == "__main__":
    main()
