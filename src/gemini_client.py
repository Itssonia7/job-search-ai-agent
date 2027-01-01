"""Shared Google Gen AI SDK helpers used by Careerly AI.

The module centralizes API-key lookup, client construction, text generation,
and embedding generation so all application features use the same SDK setup.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_TEXT_MODEL = "gemini-3.5-flash"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


def get_gemini_api_key() -> str | None:
    """Return the API key from Streamlit secrets or the environment."""
    secret_value: str | None = None
    try:
        secret_value = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        # Streamlit raises when no secrets.toml is configured. Environment
        # variables remain a supported configuration path.
        secret_value = None

    return secret_value or os.getenv("GEMINI_API_KEY")


def _create_client(api_key: str) -> Any:
    """Create a Google Gen AI client, importing the SDK only when required."""
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The google-genai package is not installed. "
            "Install project dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    return genai.Client(api_key=api_key)


def generate_text(prompt: str, model: str | None = None) -> str:
    """Generate text from a prompt using the Google Gen AI SDK."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    model_name = model or os.getenv("GEMINI_MODEL", DEFAULT_TEXT_MODEL)
    client = _create_client(api_key)

    # The SDK client supports context management; this closes its underlying
    # HTTP resources after the request has completed.
    with client as active_client:
        response = active_client.models.generate_content(
            model=model_name,
            contents=prompt,
        )

    response_text = getattr(response, "text", None)
    if not isinstance(response_text, str) or not response_text.strip():
        raise RuntimeError("Gemini returned an empty text response.")

    return response_text


def generate_embeddings(
    texts: str | Sequence[str],
    *,
    is_query: bool = False,
) -> list[float] | list[list[float]]:
    """Generate retrieval embeddings.

    A single string returns one vector. A sequence returns one vector per text.
    The same Gemini embedding model and default dimensionality are used for
    document and query vectors so they remain compatible in ChromaDB.
    """
    is_single = isinstance(texts, str)
    contents = [texts] if is_single else list(texts)
    if not contents:
        return []
    if any(not isinstance(item, str) or not item.strip() for item in contents):
        raise ValueError("all embedding inputs must be non-empty strings")

    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model_name = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    client = _create_client(api_key)

    with client as active_client:
        response = active_client.models.embed_content(
            model=model_name,
            contents=contents,
            config={"task_type": task_type},
        )

    response_embeddings = getattr(response, "embeddings", None) or []
    vectors: list[list[float]] = []
    for embedding in response_embeddings:
        values = getattr(embedding, "values", None)
        if values is None and isinstance(embedding, dict):
            values = embedding.get("values")
        if not values:
            raise RuntimeError(f"Embedding model {model_name} returned an empty vector.")
        vectors.append([float(value) for value in values])

    if len(vectors) != len(contents):
        raise RuntimeError(
            f"Embedding model {model_name} returned {len(vectors)} vectors "
            f"for {len(contents)} input texts."
        )

    return vectors[0] if is_single else vectors


def is_rate_limit_error(error: BaseException) -> bool:
    """Identify common Gemini API rate-limit / quota error representations."""
    message = str(error).lower()
    code = str(getattr(error, "code", "")).lower()
    status_code = str(getattr(error, "status_code", "")).lower()
    return any(
        marker in value
        for marker in ("429", "resourceexhausted", "resource_exhausted", "too many requests")
        for value in (message, code, status_code)
    )
