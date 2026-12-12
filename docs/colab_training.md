# Transformer training on Colab or Kaggle

Training is intentionally run on a GPU notebook. The project does not contain
pretrained weights, and no model training or timing measurement has been run as
part of this implementation. Benchmark the one-epoch smoke config first; any
runtime estimate is unmeasured and depends on the selected accelerator.

## Prepare and upload the data locally

From the repository root, after Phase 1 data and the completed human gold CSV
are present:

```powershell
python scripts/export_training_data.py --config configs/sentiment_baseline.yaml --output-dir data/export
Compress-Archive -Path README.md,pyproject.toml,src,configs,scripts,data/export -DestinationPath cfip-transformer.zip -Force
```

Upload `cfip-transformer.zip` to Google Drive. The archive includes only the
slim training partitions and gold CSV, not the full raw or interim datasets.

## Colab cells

Upload the archive to Drive at `MyDrive/cfip/cfip-transformer.zip`, then run:

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
%cd /content
!unzip -q /content/drive/MyDrive/cfip/cfip-transformer.zip -d /content/cfip
%cd /content/cfip
!python -m pip install -e '.[nlp]'
```

Run the small smoke job and retain its output on Drive:

```bash
!python -m cfip.models.transformer --config configs/sentiment_transformer_smoke.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/distilbert-smoke
```

Review `run_summary.json` token-length p50/p95/p99 and set `model.max_length` in
the full config based on those observations. The project default is 128.
Continue with the full DistilBERT run:

```bash
!python -m cfip.models.transformer --config configs/sentiment_distilbert.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/distilbert
```

For RoBERTa, run:

```bash
!python -m cfip.models.transformer --config configs/sentiment_roberta.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/roberta
```

After a notebook disconnect, rerun the same command and append `--resume`:

```bash
!python -m cfip.models.transformer --config configs/sentiment_distilbert.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/distilbert --resume
```

Run final TEST and gold evaluations explicitly after training has finished:

```bash
!python -m cfip.models.transformer --config configs/sentiment_distilbert.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/distilbert --eval-test
!python -m cfip.models.transformer --config configs/sentiment_distilbert.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/distilbert --eval-gold
```

Zip and download the completed run directory:

```bash
%cd /content/drive/MyDrive/cfip/runs
!zip -qr distilbert.zip distilbert
from google.colab import files
files.download('/content/drive/MyDrive/cfip/runs/distilbert.zip')
```

Extract it locally to `models/sentiment/distilbert/`, then from the repository
root import it into the local SQLite MLflow store:

```powershell
python -m cfip.models.import_run --run-dir models/sentiment/distilbert
```

## Kaggle notes

Attach the exported bundle as a private Kaggle dataset, enable a GPU
accelerator, copy the files under `/kaggle/working/cfip/`, then install
`.[nlp]` and run the same module commands shown above from that directory.
Write outputs to `/kaggle/working/runs/<run-name>` and use Kaggle's notebook
output or a private dataset version to persist them between sessions. Resume
using the same output directory and `--resume`; export the completed run and
import it locally as above. Benchmark the smoke run before choosing full-run
settings. No training duration has been measured here.

## ABSA on Colab or Kaggle

Prepare TRAIN and VAL locally, then explicitly prepare/export the official
gold test split for final evaluation. Keep the copied `data/export_absa/`
directory with project files when uploading. It contains slim Parquet splits
and `sha256.json`.

```powershell
python -m cfip.data.semeval_absa --config configs/absa_ate.yaml
python scripts/export_absa_data.py --config configs/absa_ate.yaml
python -m cfip.data.semeval_absa --config configs/absa_ate.yaml --eval-test
python scripts/export_absa_data.py --config configs/absa_ate.yaml --eval-test
```

In Colab, mount Drive, unpack the project archive, copy the uploaded ABSA
export under `data/export_absa/`, and install the existing NLP extra:

```python
from google.colab import drive

drive.mount("/content/drive")
```

```bash
%cd /content
!unzip -q /content/drive/MyDrive/cfip/cfip-absa-project.zip -d /content/cfip
!mkdir -p /content/cfip/data/export_absa
!cp -r /content/drive/MyDrive/cfip/data/export_absa/. /content/cfip/data/export_absa/
%cd /content/cfip
!python -m pip install -e '.[nlp]'
```

Run both one-epoch smoke configs first. They use 32 training examples and do
not produce reportable results:

```bash
!python -m cfip.models.absa_ate --config configs/absa_ate_smoke.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/ate-smoke
!python -m cfip.models.absa_apc --config configs/absa_apc_smoke.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/apc-smoke
```

Then run full ATE and APC jobs, persisting output directories to Drive:

```bash
!python -m cfip.models.absa_ate --config configs/absa_ate.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/ate
!python -m cfip.models.absa_apc --config configs/absa_apc.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/apc
```

After a disconnect, rerun the corresponding command with `--resume`. Open the
official gold test split only after model selection:

```bash
!python -m cfip.models.absa_ate --config configs/absa_ate.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/ate --eval-test
!python -m cfip.models.absa_apc --config configs/absa_apc.yaml --override output_dir=/content/drive/MyDrive/cfip/runs/apc --eval-test
!python -m cfip.models.absa_pipeline --config configs/absa_pipeline.yaml --override ate_model_dir=/content/drive/MyDrive/cfip/runs/ate/best_model --override apc_model_dir=/content/drive/MyDrive/cfip/runs/apc/best_model --override model_run_output_dir=/content/drive/MyDrive/cfip/runs/absa-end-to-end --eval-test
```

The end-to-end test command prints sentence counts, gold/predicted/true-positive
counts, and exact-span-and-polarity precision, recall, and F1 for the combined
test set and each domain. It writes the same report, including sentence-bootstrap
95% CIs, to `metrics_test.json` in `model_run_output_dir`. Point this config
value at mounted Drive so the report persists when the Colab VM is deleted.

Create a lean tar.gz containing run artifacts but excluding per-epoch
checkpoints. List entries, count them, and check that no checkpoint paths are
listed:

```bash
%cd /content/drive/MyDrive/cfip/runs
!tar -czf absa-runs-lean.tar.gz --exclude='*/checkpoints' --exclude='*/checkpoints/*' ate apc
!tar -tzf absa-runs-lean.tar.gz | tee absa-runs-contents.txt
!wc -l absa-runs-contents.txt
!tar -tzf absa-runs-lean.tar.gz | grep '/checkpoints/'
```

The grep command should print no entries. Download the archive and extract it
locally so the directories are `models/absa/ate/` and `models/absa/apc/`, then
import each run into local SQLite MLflow:

```powershell
python -m cfip.models.import_run --run-dir models/absa/ate
python -m cfip.models.import_run --run-dir models/absa/apc
```

For Amazon inference, after the saved artifacts are in place, run:

```powershell
python scripts/apply_absa_to_amazon.py --config configs/absa_pipeline.yaml
python -m cfip.features.aspect_normalize --config configs/aspect_normalization.yaml
```

The pipeline config defaults Amazon inputs to the slim
`data/export/train.parquet` and `data/export/val.parquet` exports. These must
contain `review_id`, `category`, `text`, `label`, and `split`; set
`data.amazon_input_format: processed` to use the full processed schema instead.
On Colab, use the saved model directories and configured sample/chunk/output
values explicitly:

```bash
!python scripts/apply_absa_to_amazon.py --config configs/absa_pipeline.yaml --override ate_model_dir=/content/cfip/models/absa/ate/best_model --override apc_model_dir=/content/cfip/models/absa/apc/best_model --override data.amazon_sample_size=50000 --override data.amazon_chunk_size=500 --override data.amazon_output_path=/content/cfip/data/insights/aspects_raw.parquet
```

This command reads only the configured TRAIN and VAL files, never TEST. It
writes resumable chunk files under
`data/insights/.aspects_raw_chunks/`, assembles
`data/insights/aspects_raw.parquet`, and creates a manual `human_ok` sample
CSV. `inference.ate_batch_size` (32 texts) and
`inference.apc_batch_size` (64 sentence/aspect pairs) control GPU
micro-batches; both stages sort by encoded length and restore input order.
After a disconnect, rerun the same command with the same input/model files
and settings; completed chunks are skipped and missing chunks are processed.
Aspect normalization uses
`en_core_web_sm` when available; otherwise it logs that lemmatization was
skipped. Training and inference timing on a Colab T4 is unmeasured; benchmark
the smoke configs on the selected T4 before planning a full run.
