.PHONY: setup lint test data train-baseline serve dashboard
PYTHON ?= python

ifeq ($(OS),Windows_NT)
VENV_BIN = .venv/Scripts
else
VENV_BIN = .venv/bin
endif

setup:
	$(PYTHON) -m venv .venv
	$(VENV_BIN)/python -m pip install --upgrade pip
	$(VENV_BIN)/python -m pip install -e ".[dev]"
	$(VENV_BIN)/pre-commit install

lint:
	$(VENV_BIN)/ruff check .
	$(VENV_BIN)/ruff format --check .
	$(VENV_BIN)/mypy src/

test:
	$(VENV_BIN)/pytest

data:
	$(VENV_BIN)/python -m cfip.data.ingest --config configs/data.yaml
	$(VENV_BIN)/python -m cfip.data.clean --config configs/data.yaml
	$(VENV_BIN)/python -m cfip.data.split --config configs/data.yaml

train-baseline:
	$(VENV_BIN)/python -m cfip.models.baseline --config configs/sentiment_baseline.yaml

serve:
	HF_HUB_OFFLINE=1 $(VENV_BIN)/uvicorn cfip.serving.app:app --host 127.0.0.1 --port 8000

dashboard:
	$(VENV_BIN)/streamlit run dashboard/app.py
