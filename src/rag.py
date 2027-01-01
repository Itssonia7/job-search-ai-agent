"""Retrieval-augmented generation helpers for Careerly AI.

Privacy model
-------------
Careerly AI currently has no authenticated account identity. Until account
authentication exists, private resume data is isolated by Streamlit browser
session, not by a persistent user account. Shared career documents are visible
to every session; resume chunks are visible only to the session that uploaded
them. The session identifier is generated server-side and is never accepted
from the uploaded file or from user input.

The v2 Chroma collection intentionally does not read records from the legacy
``career_assistant`` collection. Those older records did not carry an access
scope and therefore cannot safely be classified as shared or private.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, Sequence

import streamlit as st
from dotenv import load_dotenv

from src.pdf_reader import extract_text_from_pdf

load_dotenv()

logger = logging.getLogger(__name__)

CHROMA_COLLECTION_NAME = "career_assistant_v2"
DEFAULT_CHROMA_PATH = "./chroma_db"


def _get_api_key() -> str | None:
    """Read the Gemini key from Streamlit secrets or the environment."""
    try:
        secret_value = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        # Streamlit raises when no secrets.toml exists. Environment variables
        # remain a supported configuration path.
        secret_value = None

    return secret_value or os.getenv("GEMINI_API_KEY")


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into word-boundary chunks with a character-based overlap."""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = start
        current_length = 0

        while end < len(words):
            word_length = len(words[end])
            additional_length = word_length if end == start else word_length + 1
            if end > start and current_length + additional_length > chunk_size:
                break
            current_length += additional_length
            end += 1
            # Include a single oversized word rather than producing no chunk.
            if current_length >= chunk_size:
                break

        if end == start:
            end += 1

        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Move the next start backward enough to retain approximately the
        # requested number of overlap characters, without looping forever.
        next_start = end
        overlap_length = 0
        while next_start > start:
            candidate_length = len(words[next_start - 1])
            if next_start < end:
                candidate_length += 1
            if overlap_length + candidate_length > chunk_overlap:
                break
            overlap_length += candidate_length
            next_start -= 1

        start = next_start if next_start > start else end

    return chunks


def get_embeddings(texts: str | Sequence[str], is_query: bool = False) -> list[float] | list[list[float]]:
    """Generate Gemini embeddings using the configured API key.

    A single string returns one vector. A sequence returns one vector per item.
    """
    api_key = _get_api_key()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError("The google-generativeai package is not installed.") from exc

    genai.configure(api_key=api_key)
    is_single = isinstance(texts, str)
    contents = [texts] if is_single else list(texts)
    if not contents:
        return []

    task_type = "retrieval_query" if is_query else "retrieval_document"
    last_error: Exception | None = None

    for model_name in ("models/gemini-embedding-001", "models/text-embedding-004"):
        try:
            response = genai.embed_content(
                model=model_name,
                content=contents,
                task_type=task_type,
            )
            embeddings = response.get("embedding", [])
            if not embeddings:
                raise RuntimeError(f"The embedding model {model_name} returned no vectors.")
            return embeddings[0] if is_single else embeddings
        except Exception as exc:
            last_error = exc
            logger.warning("Embedding request failed for %s: %s", model_name, exc)

    raise RuntimeError(f"Embedding API error: {last_error}") from last_error


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    """Compute cosine similarity, returning zero for invalid/zero vectors."""
    if not vector_a or not vector_b or len(vector_a) != len(vector_b):
        return 0.0

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(value * value for value in vector_a))
    norm_b = math.sqrt(sum(value * value for value in vector_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def _make_result(documents: list[dict[str, Any]], distances: list[float]) -> dict[str, list[list[Any]]]:
    """Return a Chroma-compatible result shape for the application."""
    return {
        "ids": [[doc.get("id", "") for doc in documents]],
        "documents": [[doc["text"] for doc in documents]],
        "metadatas": [[doc.get("metadata") or {} for doc in documents]],
        "distances": [distances],
    }


def simple_text_search(
    query: str,
    documents: Sequence[dict[str, Any]],
    n_results: int = 5,
) -> dict[str, list[list[Any]]]:
    """Fallback keyword search over documents already filtered for access."""
    if n_results <= 0:
        return _make_result([], [])

    query_words = set(query.lower().split())
    scored_docs: list[tuple[int, dict[str, Any]]] = []

    for document in documents:
        document_words = set(document.get("text", "").lower().split())
        score = len(query_words.intersection(document_words))
        scored_docs.append((score, document))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    selected = [document for _, document in scored_docs[:n_results]]
    distances = [1.0 / (score + 1.0) for score, _ in scored_docs[:n_results]]
    return _make_result(selected, distances)


def _is_visible_to_session(metadata: dict[str, Any], session_id: str) -> bool:
    """Fail closed: only shared documents and this session's documents pass."""
    access_scope = metadata.get("access_scope")
    if access_scope == "shared":
        return True
    return access_scope == "session" and metadata.get("session_id") == session_id


class InMemoryStore:
    """Small per-session fallback store used when Chroma is unavailable."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []

    def add_documents(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]] | None,
        metadatas: Sequence[dict[str, Any]] | None = None,
        ids: Sequence[str] | None = None,
    ) -> None:
        if not texts:
            return

        metadata_list = list(metadatas) if metadatas is not None else [{} for _ in texts]
        embedding_list = list(embeddings) if embeddings is not None else [None] * len(texts)
        id_list = list(ids) if ids is not None else [str(uuid.uuid4()) for _ in texts]

        if not (len(texts) == len(metadata_list) == len(embedding_list) == len(id_list)):
            raise ValueError("texts, embeddings, metadatas, and ids must have matching lengths")

        existing_by_id = {document["id"]: document for document in self.documents}
        for text, embedding, metadata, document_id in zip(
            texts, embedding_list, metadata_list, id_list
        ):
            existing_by_id[document_id] = {
                "id": document_id,
                "text": text,
                "embedding": list(embedding) if embedding is not None else None,
                "metadata": dict(metadata or {}),
            }
        self.documents = list(existing_by_id.values())

    def visible_documents(self, session_id: str) -> list[dict[str, Any]]:
        return [
            document
            for document in self.documents
            if _is_visible_to_session(document.get("metadata") or {}, session_id)
        ]

    def query(
        self,
        query_embedding: Sequence[float] | None,
        n_results: int = 5,
        session_id: str = "",
    ) -> dict[str, list[list[Any]]]:
        visible = self.visible_documents(session_id)
        scored: list[tuple[float, dict[str, Any]]] = []

        for document in visible:
            embedding = document.get("embedding")
            score = (
                cosine_similarity(query_embedding, embedding)
                if query_embedding is not None and embedding is not None
                else 0.0
            )
            scored.append((score, document))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected_pairs = scored[:max(0, n_results)]
        return _make_result(
            [document for _, document in selected_pairs],
            [1.0 - score for score, _ in selected_pairs],
        )

    def delete_resume_chunks(self, session_id: str) -> None:
        self.documents = [
            document
            for document in self.documents
            if not (
                (document.get("metadata") or {}).get("access_scope") == "session"
                and (document.get("metadata") or {}).get("session_id") == session_id
                and (document.get("metadata") or {}).get("source_type") == "resume"
            )
        ]


class RAGVectorStore:
    """Shared Chroma collection with session-scoped private resume records."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or uuid.uuid4().hex
        self.use_chroma = False
        self.chroma_client = None
        self.collection = None
        self.in_memory_store = InMemoryStore()

        persist_path = os.getenv("CAREERLY_CHROMA_PATH", DEFAULT_CHROMA_PATH)
        try:
            import chromadb

            self.chroma_client = chromadb.PersistentClient(path=persist_path)
            # Use a new collection because legacy records have no trustworthy
            # access_scope/session_id metadata and must not be exposed.
            self.collection = self.chroma_client.get_or_create_collection(
                name=CHROMA_COLLECTION_NAME
            )
            self.use_chroma = True
        except Exception as exc:
            logger.warning("ChromaDB is unavailable; using in-memory RAG: %s", exc)
            self.use_chroma = False

    def _visible_where(self) -> dict[str, Any]:
        return {
            "$or": [
                {"access_scope": "shared"},
                {
                    "$and": [
                        {"access_scope": "session"},
                        {"session_id": self.session_id},
                    ]
                },
            ]
        }

    @staticmethod
    def _document_id(text: str, metadata: dict[str, Any]) -> str:
        identity = "\0".join(
            [
                str(metadata.get("access_scope", "")),
                str(metadata.get("session_id", "")),
                str(metadata.get("source_file", "")),
                str(metadata.get("source_type", "")),
                str(metadata.get("chunk_index", "")),
                text,
            ]
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def has_shared_source(self, source_hash: str, source_file: str) -> bool:
        """Return True when this exact shared file version is already indexed."""
        if not self.use_chroma or self.collection is None:
            return False
        try:
            result = self.collection.get(
                where={
                    "$and": [
                        {"access_scope": "shared"},
                        {"source_hash": source_hash},
                        {"source_file": source_file},
                    ]
                },
                include=["metadatas"],
            )
            return bool(result and result.get("ids"))
        except Exception as exc:
            logger.warning("Could not check indexed shared source: %s", exc)
            return False

    def delete_shared_source(self, source_file: str) -> None:
        """Replace only shared chunks belonging to one bundled source file."""
        if self.use_chroma and self.collection is not None:
            try:
                self.collection.delete(
                    where={
                        "$and": [
                            {"access_scope": "shared"},
                            {"source_file": source_file},
                        ]
                    }
                )
            except Exception as exc:
                logger.warning("Could not replace old shared source %s: %s", source_file, exc)

        self.in_memory_store.documents = [
            document
            for document in self.in_memory_store.documents
            if not (
                (document.get("metadata") or {}).get("access_scope") == "shared"
                and (document.get("metadata") or {}).get("source_file") == source_file
            )
        ]

    def add_documents(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]] | None,
        metadatas: Sequence[dict[str, Any]] | None = None,
        access_scope: str = "session",
    ) -> None:
        if not texts:
            return
        if access_scope not in {"shared", "session"}:
            raise ValueError("access_scope must be either 'shared' or 'session'")

        metadata_list = list(metadatas) if metadatas is not None else [{} for _ in texts]
        if len(metadata_list) != len(texts):
            raise ValueError("metadatas must have the same number of items as texts")

        normalized_metadata: list[dict[str, Any]] = []
        ids: list[str] = []
        for text, original_metadata in zip(texts, metadata_list):
            metadata = dict(original_metadata or {})
            metadata["access_scope"] = access_scope
            if access_scope == "session":
                # Do not trust a caller-supplied owner/session value.
                metadata["session_id"] = self.session_id
            else:
                metadata.pop("session_id", None)
            normalized_metadata.append(metadata)
            ids.append(self._document_id(text, metadata))

        embedding_list: list[Sequence[float]] | None
        if embeddings is None:
            embedding_list = None
        else:
            embedding_list = list(embeddings)
            if len(embedding_list) != len(texts) or any(item is None for item in embedding_list):
                raise ValueError("embeddings must contain one non-empty vector per text")

        # Always populate memory so the current session can fall back if Chroma
        # later becomes unavailable. IDs are deterministic, so reruns upsert.
        self.in_memory_store.add_documents(
            texts, embedding_list, normalized_metadata, ids
        )

        if not self.use_chroma or self.collection is None or embedding_list is None:
            return

        try:
            self.collection.upsert(
                ids=ids,
                documents=list(texts),
                embeddings=[list(vector) for vector in embedding_list],
                metadatas=normalized_metadata,
            )
        except Exception as exc:
            logger.warning("Chroma upsert failed; session memory fallback remains active: %s", exc)

    def query(
        self,
        query_text: str,
        query_embedding: Sequence[float] | None,
        n_results: int = 5,
    ) -> dict[str, list[list[Any]]]:
        if n_results <= 0:
            return _make_result([], [])

        if self.use_chroma and self.collection is not None and query_embedding is not None:
            try:
                results = self.collection.query(
                    query_embeddings=[list(query_embedding)],
                    n_results=n_results,
                    where=self._visible_where(),
                )
                if results and results.get("documents") and results["documents"][0]:
                    return results
            except Exception as exc:
                logger.warning("Chroma vector query failed; trying safe fallback: %s", exc)

        # Keyword fallback queries only records with an explicit shared scope
        # or this session's private session_id. Legacy records are excluded.
        if self.use_chroma and self.collection is not None:
            try:
                stored = self.collection.get(
                    where=self._visible_where(),
                    include=["documents", "metadatas"],
                )
                chroma_documents = []
                stored_texts = stored.get("documents") or []
                stored_metadatas = stored.get("metadatas") or []
                stored_ids = stored.get("ids") or []
                for index, text in enumerate(stored_texts):
                    metadata = stored_metadatas[index] if index < len(stored_metadatas) else {}
                    document_id = stored_ids[index] if index < len(stored_ids) else ""
                    if text is not None and _is_visible_to_session(metadata or {}, self.session_id):
                        chroma_documents.append(
                            {"id": document_id, "text": text, "metadata": metadata or {}}
                        )
                if chroma_documents:
                    return simple_text_search(query_text, chroma_documents, n_results)
            except Exception as exc:
                logger.warning("Chroma keyword fallback failed: %s", exc)

        visible_memory = self.in_memory_store.visible_documents(self.session_id)
        if query_embedding is not None:
            return self.in_memory_store.query(
                query_embedding, n_results=n_results, session_id=self.session_id
            )
        return simple_text_search(query_text, visible_memory, n_results)

    def delete_resume_chunks(self) -> None:
        """Delete only the current session's resume chunks, never other users'."""
        if self.use_chroma and self.collection is not None:
            try:
                self.collection.delete(
                    where={
                        "$and": [
                            {"access_scope": "session"},
                            {"session_id": self.session_id},
                            {"source_type": "resume"},
                        ]
                    }
                )
            except Exception as exc:
                logger.warning("Could not delete this session's old resume chunks: %s", exc)

        self.in_memory_store.delete_resume_chunks(self.session_id)


def _get_session_id() -> str:
    """Get or create the server-generated identifier for this Streamlit session."""
    if "rag_session_id" not in st.session_state:
        st.session_state["rag_session_id"] = uuid.uuid4().hex
    return st.session_state["rag_session_id"]


def _get_vector_store() -> RAGVectorStore:
    """Return a vector store bound to the current Streamlit session."""
    session_id = _get_session_id()
    vector_store = st.session_state.get("vector_store")
    if vector_store is None or getattr(vector_store, "session_id", None) != session_id:
        vector_store = RAGVectorStore(session_id=session_id)
        st.session_state["vector_store"] = vector_store
    return vector_store


def _file_sha256(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def initialize_rag() -> None:
    """Initialize this session's store and index bundled shared PDF guides."""
    vector_store = _get_vector_store()
    if "processed_documents" not in st.session_state:
        st.session_state["processed_documents"] = set()

    documents_directory = Path("documents")
    documents_directory.mkdir(parents=True, exist_ok=True)
    Path("uploads").mkdir(parents=True, exist_ok=True)

    for file_path in sorted(documents_directory.glob("*.pdf")):
        try:
            source_file = file_path.name
            source_hash = _file_sha256(str(file_path))
            processing_key = f"{source_file}:{source_hash}"

            if processing_key in st.session_state["processed_documents"]:
                continue
            if vector_store.has_shared_source(source_hash, source_file):
                st.session_state["processed_documents"].add(processing_key)
                continue

            with file_path.open("rb") as pdf_file:
                text = extract_text_from_pdf(pdf_file)

            if not text or text.startswith("Error"):
                logger.warning("Could not extract text from shared PDF %s", source_file)
                continue

            chunks = chunk_text(text)
            if not chunks:
                continue

            lowered_name = source_file.lower()
            source_type = "career_guide"
            if "interview" in lowered_name:
                source_type = "interview_guide"
            elif "resume" in lowered_name:
                source_type = "resume"

            # Replace stale chunks only within this explicitly shared source.
            vector_store.delete_shared_source(source_file)
            try:
                embeddings = get_embeddings(chunks)
            except Exception as exc:
                logger.warning("Embeddings unavailable for shared PDF %s: %s", source_file, exc)
                embeddings = None
                try:
                    st.warning(
                        f"⚠️ Embeddings failed for {source_file}. Using text search for this session."
                    )
                except Exception:
                    pass

            metadata = [
                {
                    "source_file": source_file,
                    "source_type": source_type,
                    "chunk_index": index,
                    "source_hash": source_hash,
                }
                for index in range(len(chunks))
            ]
            vector_store.add_documents(
                chunks,
                embeddings,
                metadata,
                access_scope="shared",
            )
            st.session_state["processed_documents"].add(processing_key)

        except Exception as exc:
            logger.exception("Error loading shared PDF %s: %s", file_path.name, exc)
            try:
                st.error(f"Error loading {file_path.name}: {exc}")
            except Exception:
                pass


def process_uploaded_resume(uploaded_file: Any) -> str | None:
    """Process a resume and store its chunks only in the current session scope.

    The raw uploaded PDF is read in memory rather than written to a shared
    uploads/ filename, preventing filename collisions and unnecessary raw-file
    persistence. The extracted chunks are persisted in Chroma with session ID
    metadata when embeddings are available.
    """
    if uploaded_file is None:
        return None

    try:
        if hasattr(uploaded_file, "getvalue"):
            file_bytes = uploaded_file.getvalue()
        else:
            file_bytes = bytes(uploaded_file.getbuffer())

        if not file_bytes:
            return "Error processing resume: the uploaded file is empty."

        original_name = Path(str(getattr(uploaded_file, "name", "resume.pdf"))).name
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", original_name).strip("._")
        display_name = safe_name or "resume.pdf"

        text = extract_text_from_pdf(io.BytesIO(file_bytes))
        if not text or text.startswith("Error"):
            return text if text else "Error extracting text from resume PDF"

        chunks = chunk_text(text)
        if not chunks:
            return "No text chunks found in resume"

        try:
            embeddings = get_embeddings(chunks)
        except Exception as exc:
            logger.warning("Resume embeddings unavailable; using session text search: %s", exc)
            embeddings = None
            try:
                st.warning("⚠️ Resume embeddings failed. Using text search for this session.")
            except Exception:
                pass

        vector_store = _get_vector_store()
        # Deletion is scoped to the current session, so this cannot remove
        # another browser session's resume.
        vector_store.delete_resume_chunks()

        metadata = [
            {
                "source_file": display_name,
                "source_type": "resume",
                "chunk_index": index,
            }
            for index in range(len(chunks))
        ]
        vector_store.add_documents(
            chunks,
            embeddings,
            metadata,
            access_scope="session",
        )

        st.session_state["resume_text"] = text
        return text

    except Exception as exc:
        logger.exception("Resume processing failed: %s", exc)
        return f"Error processing resume: {exc}"


def retrieve_context(user_question: str, n_results: int = 5) -> str:
    """Retrieve shared career guidance plus this session's private resume text."""
    if "vector_store" not in st.session_state:
        return ""
    if not user_question or not user_question.strip():
        return ""

    vector_store = _get_vector_store()
    query_embedding = None
    try:
        query_embedding = get_embeddings(user_question, is_query=True)
    except Exception as exc:
        logger.warning("Query embeddings unavailable; using keyword search: %s", exc)

    results = vector_store.query(
        user_question,
        query_embedding,
        n_results=n_results,
    )

    if not results or not results.get("documents") or not results["documents"][0]:
        return ""

    formatted_context: list[str] = []
    documents = results["documents"][0]
    raw_metadatas = results.get("metadatas")
    metadatas = (
        raw_metadatas[0]
        if raw_metadatas and raw_metadatas[0] is not None
        else [{} for _ in documents]
    )

    for document, metadata in zip(documents, metadatas):
        metadata = metadata or {}
        source_file = metadata.get("source_file", "unknown")
        source_type = metadata.get("source_type", "unknown")
        formatted_context.append(
            f"[{str(source_type).upper()} from {source_file}]:\n{document}"
        )

    return "\n\n---\n\n".join(formatted_context)
