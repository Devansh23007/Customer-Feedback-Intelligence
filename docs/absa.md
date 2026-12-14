# SemEval ABSA workflow

## Input and annotation policy

The ABSA pipeline reads the untouched official XML files from
`data/raw/semeval2014/`. It does not pass the XML text through the Amazon
cleaning code; source text is preserved after XML entity decoding so the
source `from`/`to` offsets remain applicable. Each accepted term is checked
against `text[from:to]`. Empty spans and the literal `NULL` term are omitted;
an invalid offset or text mismatch stops parsing.

The parser preserves all valid annotations and saves `aspect_terms` as a JSON
list in each sentence Parquet row. It counts repeated identical spans and
overlapping span pairs in the data card. For ATE, identical duplicates are
collapsed. Overlaps are resolved deterministically by sorting on start offset,
then choosing the longer span when starts tie; a later span that intersects a
kept span is skipped for BIO targets. Original annotations remain in Parquet
so this ATE-only resolution is inspectable. Sentences without terms are
retained and produce all-O ATE targets.

Polarity values map to `pos`, `neu`, `neg`, and `conflict`. With the default
`data.include_conflict: false`, conflict terms remain ATE targets but are
omitted from APC targets and counted in the data card and APC run summary. Set
`data.include_conflict=true` to train/evaluate the four-class APC
configuration. Regenerate the prepared splits and export after changing this
setting.

## Split and test access

The official SemEval training XML files are pooled across laptops and
restaurants, then a seeded 10% validation sample is carved out independently
within each domain. Records are sentence rows, so a sentence cannot appear in
both partitions. Official gold test XML files are not opened by default
preparation or export commands. They are read only by explicit `--eval-test`
commands.

Run locally from the repository root:

```powershell
python -m cfip.data.semeval_absa --config configs/absa_ate.yaml
python scripts/export_absa_data.py --config configs/absa_ate.yaml
python -m cfip.data.semeval_absa --config configs/absa_ate.yaml --eval-test
python scripts/export_absa_data.py --config configs/absa_ate.yaml --eval-test
```

The exporter writes `train.parquet`, `val.parquet`, and `sha256.json` under
`data/export_absa/`; with `--eval-test`, it also writes `test.parquet`. Each
row contains `sentence_id`, `domain`, `text`, `aspect_terms`, `apc_terms`, and
`split`. The JSON data card in `data/processed/` reports sentence and term
counts by domain and split, polarity counts, no-aspect shares, term character
length summaries, conflict drops, duplicate spans, and overlap pairs. The card
is logged by the CLI and saved as `absa_data_card.json`.

## Scope limits

The labeled ABSA source domains are laptops and restaurants. SemEval does not
cover Amazon Beauty or Home & Kitchen reviews, so Amazon inference is a
domain-shifted use case. `data/insights/aspect_precision_sample.csv` provides
100 extracted review/term/polarity rows with a blank `human_ok` column for
manual quality review. No aspect taxonomy is imposed: normalized cluster
canonical names are selected from observed terms for human inspection.

## Review and override aspect clusters

Sort `data/insights/aspect_clusters.csv` by `counts` in descending order and
review the top 100 clusters. Record each correction in
`configs/aspect_overrides.csv` using `term_or_cluster`, `action`, and `target`.
Use `merge_into` to assign a normalized term or cluster to a canonical aspect,
`split_off` to give matched terms their own canonical names, and `drop` to mark
non-aspect mentions. Dropped mentions remain in the normalized Parquet with
`is_dropped=true` and no `canonical_aspect_final`. Re-run normalization with
`python -m cfip.features.aspect_normalize --config configs/aspect_normalization.yaml`.
The output keeps the original `canonical_aspect`, adds `canonical_aspect_final`,
and writes override counts to `data/insights/aspect_overrides_report.csv`.
Normalization trims edge punctuation before clustering and keeps rejected rows
with `is_dropped` and `drop_reason`; `data/insights/aspect_cleaning_report.csv`
counts each cleaning rule. It then strips configured edge function words from
`configs/aspect_function_words.csv` and reports affected mentions and removed
word counts. Generic terms are configured in
`configs/aspect_generic_terms.csv`, kept with `is_generic=true`, and have no
canonical value, so they do not enter aspect aggregates. Clustering uses
average linkage and configured representative-distance and cluster-size limits.
The main cluster CSV is sorted by mention count and includes member count and
the five most frequent members. Per-cluster member lists at the configured
diagnostic thresholds are written to
`data/insights/aspect_cluster_diagnostics.csv`.
