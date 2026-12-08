# Phase 1A data ingestion

Run the pipeline from the repository root after installing its data dependencies.
Amazon Reviews 2023 is attempted through the configured Hugging Face `datasets` loader;
the loader is not guaranteed to work in every local `datasets` version or account
environment. It does not alter `data/raw/` and writes canonical records to
`data/interim/reviews.parquet`.

```powershell
./tasks.ps1 setup
& .\.venv\Scripts\python.exe -m pip install -e ".[dev,nlp]"
```

Place these files locally before running the full pipeline:

| Dataset | Required file location | Required input columns/content |
|---|---|---|
| Amazon local fallback, one file per configured category | `data/raw/amazon/Electronics.parquet`, `data/raw/amazon/Home_and_Kitchen.parquet`, `data/raw/amazon/Beauty_and_Personal_Care.parquet` | Parquet columns `parent_asin`, `text`, `rating`, and `timestamp`; `review_id` is optional. The loader takes at most the configured per-category cap. |
| SemEval-2014 Task 4 | `data/raw/semeval2014/Restaurants_Train_v2.xml`, `data/raw/semeval2014/Restaurants_Test_Gold.xml`, `data/raw/semeval2014/Laptop_Train_v2.xml`, `data/raw/semeval2014/Laptops_Test_Gold.xml` | Official sentence XML. Files are read in place and never rewritten. |
| Twitter Customer Support | `data/raw/twitter_customer_support/twcs.csv` | CSV columns `tweet_id`, `text`, `created_at`, and `in_response_to_tweet_id`. The configured cap is applied when reading. |

Download SemEval and Twitter from their official distribution pages under the
applicable license and copy the named files to the paths above. This repository
does not guess or embed download URLs. If the automatic Amazon loader fails, put
the named category Parquet files in place and rerun; its error reports the exact
fallback path and columns.

Then run:

```powershell
./tasks.ps1 data
```

The equivalent Make target is `make data`. The commands write only interim and
processed Parquet files plus a split manifest and SHA-256 file. The 80/10/10
GroupShuffleSplit applies to rows marked `unassigned` (the Amazon review split).
SemEval's official train/test file membership and Twitter's test assignment are
preserved. SemEval does not provide product IDs, so its loader assigns a stable
sentence-level grouping key; Twitter uses the direct reply parent (or its own tweet
ID for a root tweet) as a conversation grouping key. These are source-specific
grouping proxies, not verified product identifiers. Neither source has
rating-derived sentiment labels, so their canonical `rating` and `label` fields
remain null. Amazon records use `parent_asin` as `product_id` and map ratings to
sentiment labels. SemEval aspect-term annotations remain in the untouched XML files;
the canonical review table does not flatten those annotations.
