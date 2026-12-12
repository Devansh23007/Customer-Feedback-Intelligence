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
from cfip.utils.io import write_csv_atomic, write_parquet_atomic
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


def apply_overrides(
    frame: pd.DataFrame, overrides: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply reviewed aspect overrides and return the changed-mention report."""
    required = {"term_or_cluster", "action", "target"}
    missing = required.difference(overrides.columns)
    if missing:
        raise ValueError(f"Aspect overrides missing columns: {', '.join(sorted(missing))}")

    result = frame.copy()
    result["canonical_aspect_final"] = result["canonical_aspect"]
    result["is_dropped"] = False
    normalized_overrides = overrides.fillna("").copy()
    for column in required:
        normalized_overrides[column] = normalized_overrides[column].astype(str).str.strip()
    valid_actions = {"merge_into", "split_off", "drop"}
    invalid = sorted(set(normalized_overrides["action"]) - valid_actions)
    if invalid:
        raise ValueError(f"Invalid aspect override action(s): {', '.join(invalid)}")
    if normalized_overrides["term_or_cluster"].eq("").any():
        raise ValueError("Aspect overrides require a non-empty term_or_cluster")

    duplicated = normalized_overrides.groupby("term_or_cluster", sort=False)
    for key, group in duplicated:
        definitions = group[["action", "target"]].drop_duplicates()
        if len(definitions) > 1:
            raise ValueError(f"Conflicting aspect overrides for '{key}'")

    selectors: dict[str, pd.Series] = {}
    for key in normalized_overrides["term_or_cluster"].drop_duplicates():
        exact_term_matches = result["normalized_term"].eq(key)
        selectors[key] = (
            exact_term_matches if exact_term_matches.any() else result["canonical_aspect"].eq(key)
        )
    rows = normalized_overrides.drop_duplicates().to_dict(orient="records")
    for index, override in enumerate(rows):
        for previous in rows[:index]:
            overlap = (
                selectors[override["term_or_cluster"]] & selectors[previous["term_or_cluster"]]
            )
            same_action = (override["action"], override["target"]) == (
                previous["action"],
                previous["target"],
            )
            if overlap.any() and not same_action:
                raise ValueError(
                    "Conflicting aspect overrides overlap on mentions: "
                    f"'{previous['term_or_cluster']}' and '{override['term_or_cluster']}'"
                )

    report_rows: list[dict[str, Any]] = []
    for override in rows:
        key = override["term_or_cluster"]
        action = override["action"]
        target = override["target"]
        if action == "merge_into" and not target:
            raise ValueError(f"merge_into override for '{key}' requires a target")
        matches = selectors[key]
        old_values = result.loc[matches, "canonical_aspect_final"].copy()
        if action == "merge_into":
            result.loc[matches, "canonical_aspect_final"] = target
        elif action == "split_off":
            result.loc[matches, "canonical_aspect_final"] = result.loc[matches, "normalized_term"]
        else:
            result.loc[matches, "canonical_aspect_final"] = pd.NA
            result.loc[matches, "is_dropped"] = True
        changed = result.loc[matches, "canonical_aspect_final"].ne(old_values)
        report_rows.append(
            {
                "term_or_cluster": key,
                "action": action,
                "target": target,
                "terms_changed": int(result.loc[matches & changed, "normalized_term"].nunique()),
                "mentions_changed": int(changed.sum()),
            }
        )
    report = pd.DataFrame(
        report_rows,
        columns=["term_or_cluster", "action", "target", "terms_changed", "mentions_changed"],
    )
    return result, report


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
    overrides_path = Path(config["normalization"]["overrides_path"])
    if overrides_path.is_file():
        overrides = pd.read_csv(overrides_path, keep_default_na=False)
        normalized, override_report = apply_overrides(normalized, overrides)
    else:
        LOGGER.info("Aspect override file %s is missing; no overrides applied", overrides_path)
        normalized, override_report = apply_overrides(
            normalized, pd.DataFrame(columns=["term_or_cluster", "action", "target"])
        )
    output_path = Path(config["data"]["output_path"])
    clusters_path = Path(config["data"]["clusters_path"])
    report_path = Path(config["normalization"]["overrides_report_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clusters_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(normalized, output_path, index=False)
    write_csv_atomic(clusters, clusters_path, index=False)
    write_csv_atomic(override_report, report_path, index=False)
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
