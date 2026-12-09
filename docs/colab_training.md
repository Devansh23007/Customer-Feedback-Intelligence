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
