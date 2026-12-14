# NER annotation guide

Annotate spans in the original review text with exactly one of `PRODUCT`,
`BRAND`, or `FEATURE`. Use the smallest complete span that identifies the
entity, preserve the exact source spelling and character offsets, and do not
lemmatize or correct the text. Offsets use a zero-based start and an exclusive
end.

The configured 15–150 token length is counted by whitespace-separated tokens.
The sample is drawn only from `data/export/train.parquet` and
`data/export/val.parquet`. Reviews listed in `data/export/gold_sentiment.csv`
are excluded. The `test` split produced by the converter is the NER test split
from the reviews you annotate; it is not the sentiment test partition.

## Labels

- **PRODUCT**: the item being reviewed, including its product type or full
  product name. Annotate `nail clippers` as one PRODUCT span. Annotate
  `shampoo` as PRODUCT when shampoo itself is the item being reviewed (for
  example, “This shampoo lathers well”). Do not label a product-type word when
  it only describes another entity (for example, “shampoo scent” has FEATURE
  `scent`). For `Kallea wipes`, annotate the full phrase as PRODUCT. Because
  spaCy's standard entity spans cannot overlap, do not also annotate the nested
  `Kallea` as BRAND in that same occurrence.
- **BRAND**: a manufacturer or product brand, such as `Sony`. Do not label a
  retailer, marketplace, or review author as BRAND. If a brand is mentioned
  separately from a full product name, annotate that separate brand mention.
- **FEATURE**: a part, property, or aspect of a product that is discussed, such
  as `battery life`, `scent`, or `screen`. Use the full aspect phrase when it
  names one feature. An ABSA pre-annotation is only a suggestion; verify its
  span in the text and delete or correct it when it is wrong.

## Consistent span decisions

- **Plurals:** retain the exact plural form in the span. Annotate `nail
  clippers` and `wipes` as written; never singularize them.
- **Possessives:** omit a grammatical possessive suffix. In `Sony's cable`, the
  brand span is `Sony`; the apostrophe and `s` are outside it. Include an
  apostrophe only when it is part of the official written name.
- **PRODUCT versus FEATURE overlap:** never create overlapping spans. In “the
  battery life of this camera,” annotate `battery life` as FEATURE and do not
  also annotate the nested `battery` as PRODUCT. If a part is itself the item
  being reviewed (for example, a replacement battery), label that item
  PRODUCT instead. Decide from what the sentence says is being evaluated.
- **PRODUCT versus BRAND overlap:** when a branded product phrase is one
  contiguous item name, annotate the full phrase as PRODUCT; do not add a
  nested BRAND span. Label a separate mention of the brand as BRAND.
- **Repeated mentions:** annotate each distinct mention. Do not duplicate an
  identical span.
- **Weak suggestions:** imported predictions have `source=weak` metadata.
  Accept only correct suggestions, adjust incorrect boundaries or labels, and
  delete false positives. Add missed entities manually.

## Workflow

1. Generate the import file with `python -m cfip.data.ner_prep --mode prepare
   --config configs/ner_prep.yaml`.
2. Start Label Studio in its separate environment, create a project, set its
   labeling interface to `configs/ner_label_config.xml`, and import
   `data/ner/label_studio_import.json`.
3. Annotate the full sample, then export JSON. Keep a copy before starting a
   second pass on the selected 30 reviews.
4. Convert the completed export with the `convert` CLI mode. It creates
   disjoint 150/50/100 train/dev/NER-test DocBins, a review split manifest, and
   a per-label data card. The converter rejects overlapping spans or offsets
   that do not align to spaCy tokens.
5. Compare two passes on the same review IDs with the `agreement` CLI mode; it
   reports exact-span, label-sensitive entity precision, recall, and F1.
