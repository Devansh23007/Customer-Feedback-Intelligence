"""Normalize extracted aspect strings and cluster similar observed terms."""

from __future__ import annotations

import argparse
import importlib
import logging
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_distances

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


def clean_normalized_term(term: str) -> tuple[str, str | None]:
    """Trim edge punctuation and return a reason for terms excluded from clustering."""
    value = term.strip()
    while value and unicodedata.category(value[0]).startswith("P"):
        value = value[1:].lstrip()
    while value and unicodedata.category(value[-1]).startswith("P"):
        value = value[:-1].rstrip()
    numeric_pattern = r"(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:e[+-]?\d+)?"
    if re.fullmatch(numeric_pattern, value, flags=re.IGNORECASE):
        return value, "pure_number"
    if not any(character.isalpha() for character in value):
        return value, "no_alphabetic_character"
    if sum(character.isalpha() for character in value) < 2:
        return value, "fewer_than_two_letters"
    tokens = re.findall(r"[a-z]+", value)
    if tokens and all(token in ENGLISH_STOP_WORDS for token in tokens):
        return value, "stopwords_only"
    return value, None


def strip_edge_function_words(term: str, function_words: set[str]) -> tuple[str, int]:
    """Remove configured function words from both edges and count removed tokens."""
    tokens = term.split()
    removed = 0
    while tokens and tokens[0] in function_words:
        tokens.pop(0)
        removed += 1
    while tokens and tokens[-1] in function_words:
        tokens.pop()
        removed += 1
    return " ".join(tokens), removed


def _cluster_summary(
    mapping: dict[str, str],
    term_counts: dict[str, int],
    *,
    threshold: float,
    member_distance_threshold: float,
    max_cluster_size: int,
) -> pd.DataFrame:
    """Build one diagnostic row per cluster with size and member details."""
    grouped: dict[str, list[str]] = {}
    for term, canonical in mapping.items():
        grouped.setdefault(canonical, []).append(term)
    rows: list[dict[str, Any]] = []
    for canonical, members in grouped.items():
        ordered = sorted(members, key=lambda item: (-term_counts[item], item))
        rows.append(
            {
                "distance_threshold": threshold,
                "member_distance_threshold": member_distance_threshold,
                "max_cluster_size": max_cluster_size,
                "canonical_aspect": canonical,
                "counts": sum(term_counts[member] for member in ordered),
                "n_members": len(ordered),
                "top_members": ", ".join(ordered[:5]),
                "members": ", ".join(ordered),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "distance_threshold",
            "member_distance_threshold",
            "max_cluster_size",
            "canonical_aspect",
            "counts",
            "n_members",
            "top_members",
            "members",
        ],
    )


def _labels_for_threshold(
    hierarchy: AgglomerativeClustering, n_samples: int, threshold: float
) -> np.ndarray:
    """Cut a fitted agglomerative tree at a cosine-distance threshold."""
    parents = list(range(2 * n_samples - 1))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for merge_index, (left, right) in enumerate(hierarchy.children_):
        node = n_samples + merge_index
        if hierarchy.distances_[merge_index] <= threshold:
            parents[node] = find(int(left))
            parents[find(int(right))] = find(int(left))
        else:
            parents[node] = node
    return np.asarray([find(index) for index in range(n_samples)])


def cluster_embeddings(
    terms: list[str],
    embeddings: np.ndarray,
    *,
    term_counts: dict[str, int],
    distance_threshold: float,
    member_distance_threshold: float,
    max_cluster_size: int,
    hierarchy: AgglomerativeClustering | None = None,
) -> dict[str, str]:
    """Cluster by average linkage, then enforce size and representative-distance limits."""
    if len(terms) != len(embeddings):
        raise ValueError("terms and embeddings must have equal lengths")
    if not 0 <= distance_threshold <= 2:
        raise ValueError("distance_threshold must be between 0 and 2")
    if not 0 <= member_distance_threshold <= 2:
        raise ValueError("member_distance_threshold must be between 0 and 2")
    if max_cluster_size < 1:
        raise ValueError("max_cluster_size must be at least 1")
    unique_terms = list(dict.fromkeys(terms))
    if len(unique_terms) <= 1:
        return {term: term for term in unique_terms}
    counts = term_counts
    first_index = {term: index for index, term in enumerate(unique_terms)}
    vectors = np.asarray([embeddings[first_index[term]] for term in unique_terms], dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    vectors = np.divide(
        vectors, norms[:, None], out=np.zeros_like(vectors), where=norms[:, None] != 0
    )
    if hierarchy is None:
        hierarchy = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="cosine",
            linkage="average",
            compute_full_tree=True,
            compute_distances=True,
        ).fit(vectors)
    labels = _labels_for_threshold(hierarchy, len(unique_terms), distance_threshold)
    groups: dict[int, list[str]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(unique_terms[index])

    mapping: dict[str, str] = {}
    for members in groups.values():
        ordered = sorted(members, key=lambda item: (-int(counts[item]), item))
        subclusters: list[list[str]] = []
        representatives: list[str] = []
        for member in ordered:
            member_index = first_index[member]
            available = [
                index
                for index, _ in enumerate(representatives)
                if len(subclusters[index]) < max_cluster_size
            ]
            representative_indices = [first_index[representatives[index]] for index in available]
            if available:
                distances = cosine_distances(
                    vectors[[member_index]], vectors[representative_indices]
                )[0]
                candidates = list(zip(available, distances.tolist(), strict=True))
            else:
                candidates = []
            candidates = [item for item in candidates if item[1] <= member_distance_threshold]
            if candidates:
                selected = min(candidates, key=lambda item: (item[1], representatives[item[0]]))[0]
                subclusters[selected].append(member)
            else:
                representatives.append(member)
                subclusters.append([member])
        for representative, cluster_members in zip(representatives, subclusters, strict=True):
            mapping.update({member: representative for member in cluster_members})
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
    if "is_dropped" not in result:
        result["is_dropped"] = False
    if "is_generic" not in result:
        result["is_generic"] = False
    if "drop_reason" not in result:
        result["drop_reason"] = pd.NA
    result.loc[result["is_dropped"] | result["is_generic"], "canonical_aspect_final"] = pd.NA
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
    eligible = ~result["is_dropped"] & ~result["is_generic"]
    for key in normalized_overrides["term_or_cluster"].drop_duplicates():
        exact_term_matches = result["normalized_term"].eq(key)
        selectors[key] = (
            exact_term_matches & eligible
            if exact_term_matches.any()
            else result["canonical_aspect"].eq(key) & eligible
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
            result.loc[matches, "drop_reason"] = "manual_override"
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
    member_distance_threshold: float,
    max_cluster_size: int,
    min_cluster_count: int,
    diagnostic_thresholds: Sequence[float],
    generic_terms: set[str],
    function_words: set[str],
    nlp: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean, cluster, flag generic/rare mentions, and return quality diagnostics."""
    required = {"term", "review_id", "category", "polarity", "confidence"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Aspect input missing columns: {', '.join(sorted(missing))}")
    if min_cluster_count < 1:
        raise ValueError("min_cluster_count must be at least 1")
    if not diagnostic_thresholds:
        raise ValueError("diagnostic_thresholds must contain at least one value")
    if any(not 0 <= threshold <= 2 for threshold in diagnostic_thresholds):
        raise ValueError("diagnostic thresholds must be between 0 and 2")
    result = (
        frame.sort_values("confidence", ascending=False, kind="stable")
        .drop_duplicates(["review_id", "term"], keep="first")
        .reset_index(drop=True)
        .copy()
    )
    normalized_terms = result["term"].astype(str).map(lambda value: normalize_term(value, nlp=nlp))
    cleaned = normalized_terms.map(clean_normalized_term)
    initial_terms = cleaned.map(lambda item: item[0])
    initial_reasons = cleaned.map(lambda item: item[1])
    stripped = pd.Series(
        [
            strip_edge_function_words(value, function_words) if reason is None else (value, 0)
            for value, reason in zip(initial_terms, initial_reasons, strict=True)
        ],
        index=result.index,
    )
    result["normalized_term"] = stripped.map(lambda item: item[0])
    removed_counts = stripped.map(lambda item: item[1])
    result["drop_reason"] = initial_reasons
    for index in result.index[initial_reasons.isna() & removed_counts.gt(0)]:
        value = result.at[index, "normalized_term"]
        if not value:
            result.at[index, "drop_reason"] = "function_words_only"
        else:
            result.at[index, "drop_reason"] = clean_normalized_term(value)[1]
    result["is_dropped"] = result["drop_reason"].notna()
    result["is_generic"] = result["normalized_term"].isin(generic_terms) & ~result["is_dropped"]

    rule_names = [
        "pure_number",
        "no_alphabetic_character",
        "fewer_than_two_letters",
        "stopwords_only",
        "function_words_only",
    ]
    cleaning_report = pd.DataFrame(
        [
            {
                "drop_reason": reason,
                "mentions_dropped": int(result["drop_reason"].eq(reason).sum()),
                "mentions_changed": 0,
                "function_words_removed": 0,
            }
            for reason in rule_names
        ]
        + [
            {
                "drop_reason": "function_words_trimmed",
                "mentions_dropped": 0,
                "mentions_changed": int(removed_counts.gt(0).sum()),
                "function_words_removed": int(removed_counts.sum()),
            }
        ],
        columns=[
            "drop_reason",
            "mentions_dropped",
            "mentions_changed",
            "function_words_removed",
        ],
    )
    active = result.loc[~result["is_dropped"] & ~result["is_generic"]]
    term_counts = active["normalized_term"].value_counts().to_dict()
    terms = list(term_counts)
    if terms:
        embeddings = np.asarray(embedder.encode(terms), dtype=float)
        hierarchy = None
        if len(terms) > 1:
            max_threshold = max([distance_threshold, *diagnostic_thresholds])
            hierarchy = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=max_threshold,
                metric="cosine",
                linkage="average",
                compute_full_tree=True,
                compute_distances=True,
            ).fit(embeddings)
        mapping = cluster_embeddings(
            terms,
            embeddings,
            term_counts=term_counts,
            distance_threshold=distance_threshold,
            member_distance_threshold=member_distance_threshold,
            max_cluster_size=max_cluster_size,
            hierarchy=hierarchy,
        )
        diagnostics = pd.concat(
            [
                _cluster_summary(
                    cluster_embeddings(
                        terms,
                        embeddings,
                        term_counts=term_counts,
                        distance_threshold=threshold,
                        member_distance_threshold=member_distance_threshold,
                        max_cluster_size=max_cluster_size,
                        hierarchy=hierarchy,
                    ),
                    term_counts,
                    threshold=threshold,
                    member_distance_threshold=member_distance_threshold,
                    max_cluster_size=max_cluster_size,
                )
                for threshold in diagnostic_thresholds
            ],
            ignore_index=True,
        )
    else:
        mapping = {}
        diagnostics = pd.DataFrame(
            columns=[
                "distance_threshold",
                "member_distance_threshold",
                "max_cluster_size",
                "canonical_aspect",
                "counts",
                "n_members",
                "top_members",
                "members",
            ]
        )
    result["canonical_aspect"] = result["normalized_term"].map(mapping)
    cluster_counts = result.groupby("canonical_aspect", dropna=True).size()
    result["is_rare"] = (
        result["canonical_aspect"]
        .map(cluster_counts.lt(min_cluster_count))
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )

    clusters = _cluster_summary(
        mapping,
        term_counts,
        threshold=distance_threshold,
        member_distance_threshold=member_distance_threshold,
        max_cluster_size=max_cluster_size,
    ).drop(columns=["distance_threshold", "member_distance_threshold", "max_cluster_size"])
    clusters = clusters.sort_values(
        ["counts", "canonical_aspect"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    return result, clusters, cleaning_report, diagnostics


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
    """Load configured aspects, normalize/cluster, and atomically write quality artifacts."""
    set_seed(int(config["seed"]))
    nlp = _load_nlp(str(config["normalization"]["spacy_model"]))
    if embedder is None:
        sentence_transformers = importlib.import_module("sentence_transformers")
        embedder = sentence_transformers.SentenceTransformer(
            config["normalization"]["embedding_model"]
        )
    frame = pd.read_parquet(config["data"]["input_path"])
    generic_frame = pd.read_csv(config["normalization"]["generic_terms_path"])
    if "term" not in generic_frame:
        raise ValueError("Generic aspect term file must have a 'term' column")
    generic_terms = {
        cleaned
        for value in generic_frame["term"].dropna().astype(str)
        for cleaned, reason in [clean_normalized_term(normalize_term(value))]
        if reason is None
    }
    function_frame = pd.read_csv(config["normalization"]["function_words_path"])
    if "term" not in function_frame:
        raise ValueError("Function word file must have a 'term' column")
    function_words = set(function_frame["term"].dropna().astype(str).str.strip().str.lower())
    normalized, clusters, cleaning_report, diagnostics = normalize_frame(
        frame,
        embedder=embedder,
        nlp=nlp,
        distance_threshold=float(config["normalization"]["distance_threshold"]),
        member_distance_threshold=float(config["normalization"]["member_distance_threshold"]),
        max_cluster_size=int(config["normalization"]["max_cluster_size"]),
        min_cluster_count=int(config["normalization"]["min_cluster_count"]),
        diagnostic_thresholds=[
            float(value) for value in config["normalization"]["diagnostic_thresholds"]
        ],
        generic_terms=generic_terms,
        function_words=function_words,
    )
    for report_row in cleaning_report.itertuples(index=False):
        if report_row.drop_reason == "function_words_trimmed":
            LOGGER.info(
                "Trimmed %s function words from %s aspect mentions",
                report_row.function_words_removed,
                report_row.mentions_changed,
            )
        else:
            LOGGER.info(
                "Dropped %s aspect mentions by rule %s",
                report_row.mentions_dropped,
                report_row.drop_reason,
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
    cleaning_report_path = Path(config["normalization"]["cleaning_report_path"])
    diagnostics_path = Path(config["normalization"]["diagnostics_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clusters_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cleaning_report_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(normalized, output_path, index=False)
    write_csv_atomic(clusters, clusters_path, index=False)
    write_csv_atomic(override_report, report_path, index=False)
    write_csv_atomic(cleaning_report, cleaning_report_path, index=False)
    write_csv_atomic(diagnostics, diagnostics_path, index=False)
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
