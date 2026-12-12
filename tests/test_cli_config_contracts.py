"""Ensure YAML files used by current CLIs contain the keys those CLIs read."""

from pathlib import Path

import pytest

from cfip.utils.config import get_config_value, load_yaml

ROOT = Path(__file__).resolve().parents[1]

BASELINE_KEYS = [
    "seed",
    "data.train_path",
    "data.val_path",
    "data.test_path",
    "data.split_hash_path",
    "data.split_manifest_path",
    "data.text_col",
    "data.label_col",
    "gold.path",
    "gold.per_class",
    "model.candidates",
    "model.preprocessing",
    "model.class_weight",
    "model.tfidf",
    "model.logistic_regression.c_grid",
    "model.logistic_regression.max_iter",
    "model.linear_svc.c_grid",
    "model.linear_svc.max_iter",
    "training.validation_metric",
    "training.bootstrap_resamples",
    "training.confidence_level",
    "training.model_dir",
    "preprocessing_study.sample_size",
    "preprocessing_study.spacy_model",
    "preprocessing_study.results_path",
    "mlflow.tracking_uri",
    "mlflow.experiment",
    "mlflow.run_name",
]

TRANSFORMER_KEYS = [
    "seed",
    "labels",
    "data.train_path",
    "data.val_path",
    "data.test_path",
    "data.gold_path",
    "data.split_hash_path",
    "data.text_col",
    "data.label_col",
    "data.review_id_col",
    "data.category_col",
    "model.name",
    "model.max_length",
    "model.class_weighted_loss",
    "training.learning_rate",
    "training.batch_size",
    "training.gradient_accumulation_steps",
    "training.epochs",
    "training.warmup_ratio",
    "training.weight_decay",
    "training.fp16",
    "training.early_stopping_patience",
    "training.token_stats_sample_size",
    "training.num_workers",
    "evaluation.bootstrap_resamples",
    "evaluation.confidence_level",
    "evaluation.ece_bins",
    "mlflow.tracking_uri",
    "mlflow.experiment",
    "mlflow.run_name",
    "output_dir",
]

ABSA_DATA_KEYS = [
    "seed",
    "data.files.train.laptops",
    "data.files.train.restaurants",
    "data.files.test.laptops",
    "data.files.test.restaurants",
    "data.validation_fraction",
    "data.include_conflict",
    "data.output_dir",
    "data.export_dir",
    "data.train_path",
    "data.val_path",
    "data.test_path",
    "model.name",
    "model.max_length",
    "training.batch_size",
    "training.epochs",
    "training.learning_rate",
    "training.warmup_ratio",
    "training.weight_decay",
    "training.fp16",
    "training.early_stopping_patience",
    "training.stratified_subsample_size",
    "training.bootstrap_resamples",
    "training.confidence_level",
    "training.num_workers",
    "mlflow.tracking_uri",
    "mlflow.experiment",
    "mlflow.run_name",
    "output_dir",
]

CLI_CONFIG_KEYS = {
    "data.yaml": [
        "seed",
        "sources.amazon.dataset_id",
        "sources.amazon.raw_subdir",
        "sources.amazon.categories",
        "sources.amazon.caps",
        "sources.semeval.raw_subdir",
        "sources.semeval.files",
        "sources.twitter.category",
        "sources.twitter.raw_subdir",
        "sources.twitter.file",
        "sources.twitter.cap",
        "paths.raw_dir",
        "paths.interim_dir",
        "paths.processed_dir",
        "paths.ingested_file",
        "paths.cleaned_file",
        "paths.train_file",
        "paths.val_file",
        "paths.test_file",
        "paths.split_manifest_file",
        "paths.split_hash_file",
        "language.threshold",
        "language.min_detection_characters",
        "cleaning.min_tokens",
        "cleaning.max_tokens",
        "cleaning.repeated_punctuation_cap",
        "split.train_ratio",
        "split.validation_ratio",
        "split.test_ratio",
        "split.candidate_count",
    ],
    "eda.yaml": [
        "seed",
        "data.cleaned_path",
        "data.train_path",
        "data.val_path",
        "data.test_path",
        "output.figures_dir",
        "output.findings_path",
        "analysis.near_duplicate_sample_size",
        "analysis.near_duplicate_similarity_threshold",
        "analysis.near_duplicate_char_ngram_range",
        "analysis.emptyish_max_tokens",
        "analysis.high_rating_minimum",
        "analysis.log_odds_min_document_frequency",
        "analysis.log_odds_max_features",
        "analysis.log_odds_prior_strength",
        "analysis.top_terms_per_class",
        "analysis.negative_terms_for_rating_audit",
    ],
    "sentiment_baseline.yaml": BASELINE_KEYS,
    "sentiment_distilbert.yaml": TRANSFORMER_KEYS,
    "sentiment_roberta.yaml": TRANSFORMER_KEYS,
    "sentiment_transformer_smoke.yaml": TRANSFORMER_KEYS + ["training.stratified_subsample_size"],
    "absa_ate.yaml": ABSA_DATA_KEYS + ["training.token_stats_sample_size"],
    "absa_ate_smoke.yaml": ABSA_DATA_KEYS + ["training.token_stats_sample_size"],
    "absa_apc.yaml": ABSA_DATA_KEYS + ["model.class_weighted_loss", "model.labels"],
    "absa_apc_smoke.yaml": ABSA_DATA_KEYS + ["model.class_weighted_loss", "model.labels"],
    "absa_pipeline.yaml": [
        "seed",
        "data.test_path",
        "data.amazon_train_path",
        "data.amazon_val_path",
        "data.amazon_input_format",
        "data.amazon_output_path",
        "data.amazon_quality_path",
        "data.amazon_sample_size",
        "data.amazon_chunk_size",
        "ate_model_dir",
        "apc_model_dir",
        "ate_max_length",
        "apc_max_length",
        "inference.ate_batch_size",
        "inference.apc_batch_size",
        "evaluation.bootstrap_resamples",
        "evaluation.confidence_level",
        "model_run_output_dir",
        "mlflow.tracking_uri",
        "mlflow.experiment",
        "mlflow.run_name",
    ],
    "aspect_normalization.yaml": [
        "seed",
        "data.input_path",
        "data.output_path",
        "data.clusters_path",
        "data.text_column",
        "normalization.spacy_model",
        "normalization.embedding_model",
        "normalization.distance_threshold",
        "normalization.overrides_path",
        "normalization.overrides_report_path",
        "normalization.cleaning_report_path",
        "normalization.diagnostics_path",
        "normalization.generic_terms_path",
        "normalization.member_distance_threshold",
        "normalization.max_cluster_size",
        "normalization.min_cluster_count",
        "normalization.diagnostic_thresholds",
    ],
}
NON_CLI_CONFIGS = {"absa.yaml", "ner.yaml", "sentiment_transformer.yaml", "topics.yaml"}


def test_config_registry_classifies_every_yaml() -> None:
    """Require every config YAML to be registered or identified as a non-CLI template."""
    config_names = {path.name for path in (ROOT / "configs").glob("*.yaml")}
    assert set(CLI_CONFIG_KEYS) | NON_CLI_CONFIGS == config_names


@pytest.mark.parametrize("config_name,required_keys", CLI_CONFIG_KEYS.items())
def test_cli_yaml_has_required_keys(config_name: str, required_keys: list[str]) -> None:
    """Load each active CLI config and assert its consumed keys are present."""
    config = load_yaml(ROOT / "configs" / config_name)
    for key in required_keys:
        get_config_value(config, key, context=config_name)


def test_required_config_value_error_names_missing_key() -> None:
    """Missing nested config keys produce a direct, actionable error."""
    with pytest.raises(ValueError, match="ABSA pipeline config.*mlflow.tracking_uri"):
        get_config_value({}, "mlflow.tracking_uri", context="ABSA pipeline config")
