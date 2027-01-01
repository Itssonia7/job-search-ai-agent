"""Unit tests for the shared Google Gen AI SDK wrapper."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src import gemini_client


class FakeClient:
    def __init__(self, models):
        self.models = models
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.closed = True
        return False


class FakeModels:
    def __init__(self, *, text_response=None, embedding_response=None):
        self.text_response = text_response
        self.embedding_response = embedding_response
        self.generate_calls = []
        self.embedding_calls = []

    def generate_content(self, **kwargs):
        self.generate_calls.append(kwargs)
        return self.text_response

    def embed_content(self, **kwargs):
        self.embedding_calls.append(kwargs)
        return self.embedding_response


def test_api_key_prefers_streamlit_secret(monkeypatch):
    monkeypatch.setattr(
        gemini_client,
        "st",
        SimpleNamespace(secrets={"GEMINI_API_KEY": "streamlit-secret"}),
    )
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")

    assert gemini_client.get_gemini_api_key() == "streamlit-secret"


def test_api_key_falls_back_to_environment(monkeypatch):
    monkeypatch.setattr(gemini_client, "st", SimpleNamespace(secrets={}))
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")

    assert gemini_client.get_gemini_api_key() == "environment-key"


def test_generate_text_uses_configured_model_and_closes_client(monkeypatch):
    models = FakeModels(text_response=SimpleNamespace(text="Generated response"))
    client = FakeClient(models)
    monkeypatch.setattr(gemini_client, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(gemini_client, "_create_client", lambda api_key: client)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-flash")

    result = gemini_client.generate_text("Write a short answer")

    assert result == "Generated response"
    assert models.generate_calls == [
        {"model": "gemini-test-flash", "contents": "Write a short answer"}
    ]
    assert client.closed is True


def test_generate_text_rejects_missing_api_key(monkeypatch):
    monkeypatch.setattr(gemini_client, "get_gemini_api_key", lambda: None)

    with pytest.raises(ValueError, match="GEMINI_API_KEY is not configured"):
        gemini_client.generate_text("Prompt")


def test_generate_text_rejects_empty_response(monkeypatch):
    models = FakeModels(text_response=SimpleNamespace(text="  "))
    client = FakeClient(models)
    monkeypatch.setattr(gemini_client, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(gemini_client, "_create_client", lambda api_key: client)

    with pytest.raises(RuntimeError, match="empty text response"):
        gemini_client.generate_text("Prompt")


def test_generate_embeddings_returns_single_vector_and_query_task(monkeypatch):
    models = FakeModels(
        embedding_response=SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]
        )
    )
    client = FakeClient(models)
    monkeypatch.setattr(gemini_client, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(gemini_client, "_create_client", lambda api_key: client)

    result = gemini_client.generate_embeddings("one query", is_query=True)

    assert result == [0.1, 0.2, 0.3]
    assert models.embedding_calls[0]["model"] == "gemini-embedding-001"
    assert models.embedding_calls[0]["contents"] == ["one query"]
    assert models.embedding_calls[0]["config"] == {"task_type": "RETRIEVAL_QUERY"}
    assert client.closed is True


def test_generate_embeddings_returns_batch_and_document_task(monkeypatch):
    models = FakeModels(
        embedding_response=SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2]),
                SimpleNamespace(values=[0.3, 0.4]),
            ]
        )
    )
    client = FakeClient(models)
    monkeypatch.setattr(gemini_client, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(gemini_client, "_create_client", lambda api_key: client)

    result = gemini_client.generate_embeddings(["document one", "document two"])

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    assert models.embedding_calls[0]["config"] == {"task_type": "RETRIEVAL_DOCUMENT"}


def test_generate_embeddings_empty_input_does_not_call_api(monkeypatch):
    def fail_if_called(api_key):
        raise AssertionError("Client must not be created for empty input")

    monkeypatch.setattr(gemini_client, "_create_client", fail_if_called)
    assert gemini_client.generate_embeddings([]) == []


def test_generate_embeddings_rejects_incomplete_response(monkeypatch):
    models = FakeModels(embedding_response=SimpleNamespace(embeddings=[]))
    client = FakeClient(models)
    monkeypatch.setattr(gemini_client, "get_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(gemini_client, "_create_client", lambda api_key: client)

    with pytest.raises(RuntimeError, match="returned 0 vectors"):
        gemini_client.generate_embeddings("document")


def test_rate_limit_detection_handles_status_and_message():
    assert gemini_client.is_rate_limit_error(RuntimeError("HTTP 429 quota exceeded"))
    assert gemini_client.is_rate_limit_error(RuntimeError("ResourceExhausted"))
    assert not gemini_client.is_rate_limit_error(RuntimeError("invalid prompt"))
