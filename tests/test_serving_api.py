"""Tests for the FastAPI serving layer with stub models and optional real-model smoke."""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from cfip.serving import app as serving_app  # noqa: E402
from cfip.serving.services.loader import LoadedModels  # noqa: E402


class _FakeTensor:
    def __init__(self, data: list[Any]) -> None:
        self._data = data

    def to(self, _device: Any) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> list[Any]:
        return self._data


class _FakeTorch:
    @staticmethod
    def inference_mode() -> Any:
        return nullcontext()

    @staticmethod
    def softmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        assert dim == -1
        return tensor


class _StubSentimentTokenizer:
    def __call__(self, texts: list[str], **_kwargs: Any) -> dict[str, _FakeTensor]:
        return {"input_ids": _FakeTensor([[1, 2]] * len(texts))}


class _StubSentimentModel:
    config = SimpleNamespace(id2label={0: "neg", 1: "neu", 2: "pos"})

    def __call__(self, input_ids: _FakeTensor, **_kwargs: Any) -> Any:
        rows = input_ids.tolist()
        probs = [[0.05, 0.10, 0.85] for _ in rows]
        return SimpleNamespace(logits=_FakeTensor(probs))


class _StubABSAPipeline:
    def predict_batch(self, texts: list[str]) -> list[list[dict[str, Any]]]:
        results: list[list[dict[str, Any]]] = []
        for text in texts:
            target = "battery life"
            idx = text.find(target)
            if idx != -1:
                results.append(
                    [
                        {
                            "term": target,
                            "polarity": "pos",
                            "start": idx,
                            "end": idx + len(target),
                            "confidence": 0.92,
                        }
                    ]
                )
            else:
                results.append([])
        return results


def _stub_models(*, max_text_chars: int = 200, max_batch: int = 3) -> LoadedModels:
    return LoadedModels(
        config={
            "cleaning": {"punctuation_cap": 3},
            "limits": {"max_text_chars": max_text_chars, "max_batch": max_batch},
            "models": {
                "sentiment": {"max_length": 64},
                "ner": {"enabled": False, "max_length": 64, "batch_size": 4},
            },
        },
        device="cpu",
        torch=_FakeTorch(),
        sentiment_tokenizer=_StubSentimentTokenizer(),
        sentiment_model=_StubSentimentModel(),
        absa_pipeline=_StubABSAPipeline(),
        ner_tokenizer=None,
        ner_model=None,
        model_versions={"sentiment": "distilbert-stub", "absa": "ate+apc-stub", "ner": "disabled"},
        model_metadata={
            "sentiment": {
                "name": "sentiment",
                "version": "distilbert-stub",
                "dataset_hash": "abc",
                "metrics_summary": {"best_val_macro_f1": 0.72},
                "loaded": True,
            }
        },
    )


def _client_with_models(models: LoadedModels) -> TestClient:
    app = serving_app.create_app()
    app.state.models = models
    app.state.load_error = None
    return TestClient(app)


def test_health_models_analyze_and_ner_disabled() -> None:
    with _client_with_models(_stub_models()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        models_resp = client.get("/models")
        assert models_resp.status_code == 200
        assert models_resp.json()["models"]["sentiment"]["loaded"] is True

        resp = client.post("/analyze", json={"text": "Great battery life!"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["request_id"]
        assert body["sentiment"]["label"] == "pos"
        assert body["aspects"][0]["term"] == "battery life"
        assert body["entities"] == []
        assert body["note"] == "ner_disabled"
        assert body["model_versions"]["ner"] == "disabled"
        assert isinstance(body["latency_ms"], int)


def test_offset_mapping_maps_cleaned_spans_back_to_original_text() -> None:
    original = "  <p>Great   battery life</p>  "
    with _client_with_models(_stub_models()) as client:
        resp = client.post("/analyze", json={"text": original})
        assert resp.status_code == 200
        aspect = resp.json()["aspects"][0]
        assert original[aspect["start"] : aspect["end"]] == "battery life"
        assert aspect["term"] == "battery life"


def test_batch_preserves_order_and_enforces_limits() -> None:
    with _client_with_models(_stub_models(max_text_chars=50, max_batch=3)) as client:
        texts = ["first battery life", "second review", "third battery life"]
        resp = client.post("/batch", json={"texts": texts})
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 3
        assert len(results[0]["aspects"]) == 1
        assert results[1]["aspects"] == []
        assert len(results[2]["aspects"]) == 1

        too_many = client.post("/batch", json={"texts": ["a", "b", "c", "d"]})
        assert too_many.status_code == 422
        assert too_many.json()["error"]["code"] == "BATCH_TOO_LARGE"


def test_error_codes_for_empty_and_too_long_text() -> None:
    with _client_with_models(_stub_models(max_text_chars=20)) as client:
        empty = client.post("/analyze", json={"text": "  <p>   </p>  "})
        assert empty.status_code == 422
        assert empty.json()["error"]["code"] == "EMPTY_TEXT"

        too_long = client.post("/analyze", json={"text": "x" * 21})
        assert too_long.status_code == 422
        assert too_long.json()["error"]["code"] == "TEXT_TOO_LONG"


def test_model_unavailable_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(_config: dict[str, Any]) -> LoadedModels:
        raise FileNotFoundError("missing weights")

    monkeypatch.setattr(serving_app, "load_models", _fail)
    app = serving_app.create_app()
    with TestClient(app) as client:
        resp = client.post("/analyze", json={"text": "hello"})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_responses_expose_no_paths_or_usernames(monkeypatch: pytest.MonkeyPatch) -> None:
    username = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    forbidden = ["C:\\", "C:/", "/Users/", "/home/"]
    if username:
        forbidden.append(username)
    with _client_with_models(_stub_models()) as client:
        for method, path, payload in (
            ("GET", "/health", None),
            ("GET", "/models", None),
            ("POST", "/analyze", {"text": "Great battery life!"}),
            ("POST", "/batch", {"texts": ["Great battery life!"]}),
        ):
            r = client.request(method, path, json=payload)
            body = r.text
            for marker in forbidden:
                assert marker not in body

    def _fail(_config: dict[str, Any]) -> LoadedModels:
        raise FileNotFoundError("C:\\Users\\secret\\missing")

    monkeypatch.setattr(serving_app, "load_models", _fail)
    with TestClient(serving_app.create_app()) as client:
        err = client.post("/analyze", json={"text": "hello"}).text
        for marker in forbidden:
            assert marker not in err


def test_ner_offset_mapping_maps_cleaned_spans_back_to_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cfip.serving.services import pipeline as srv_pipeline

    models = _stub_models()
    models.ner_model = object()
    models.ner_tokenizer = object()
    models.model_versions["ner"] = "ner-stub"

    def _fake_torch_predict(_m: Any, _t: Any, rows: list[dict[str, Any]], **_kw: Any) -> Any:
        out = []
        for row in rows:
            idx = row["text"].find("Sony")
            ents = [(idx, idx + 4, "BRAND")] if idx != -1 else []
            out.append({**row, "entities": ents})
        return out

    monkeypatch.setattr(srv_pipeline, "_torch_predict", _fake_torch_predict)
    original = "  <p>My   Sony   camera works!</p>  "
    with _client_with_models(models) as client:
        resp = client.post("/analyze", json={"text": original})
        assert resp.status_code == 200
        ent = resp.json()["entities"][0]
        assert original[ent["start"] : ent["end"]] == "Sony"
        assert ent["text"] == "Sony"
        assert ent["label"] == "BRAND"


_REAL_DIRS_EXIST = all(
    Path(p).is_dir()
    for p in (
        "models/sentiment/distilbert/best_model",
        "models/absa/ate/best_model",
        "models/absa/apc/best_model",
    )
)


@pytest.mark.skipif(not _REAL_DIRS_EXIST, reason="Real model directories not present")
def test_real_models_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    app = serving_app.create_app()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        resp = client.post("/analyze", json={"text": "The battery life is great, screen is dim."})
        assert resp.status_code == 200
        body = resp.json()
        assert body["sentiment"]["label"] in {"neg", "neu", "pos"}
        assert body["note"] == "ner_disabled"
