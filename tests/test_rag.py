"""Security and regression tests for the Careerly AI RAG store."""

from __future__ import annotations

import sys
import types

import pytest

from src.rag import InMemoryStore, RAGVectorStore, cosine_similarity


class FakeChromaCollection:
    """Small Chroma test double supporting the operations used by RAGVectorStore."""

    def __init__(self):
        self.records = {}

    @classmethod
    def _matches(cls, metadata, where):
        if not where:
            return True
        if "$or" in where:
            return any(cls._matches(metadata, condition) for condition in where["$or"])
        if "$and" in where:
            return all(cls._matches(metadata, condition) for condition in where["$and"])
        return all(metadata.get(key) == value for key, value in where.items())

    def upsert(self, ids, documents, embeddings, metadatas):
        for document_id, text, embedding, metadata in zip(
            ids, documents, embeddings, metadatas
        ):
            self.records[document_id] = {
                "text": text,
                "embedding": list(embedding),
                "metadata": dict(metadata),
            }

    def get(self, where=None, include=None):
        matches = [
            (document_id, record)
            for document_id, record in self.records.items()
            if self._matches(record["metadata"], where)
        ]
        return {
            "ids": [document_id for document_id, _ in matches],
            "documents": [record["text"] for _, record in matches],
            "metadatas": [record["metadata"] for _, record in matches],
        }

    def query(self, query_embeddings, n_results, where):
        query_embedding = query_embeddings[0]
        matches = [
            (document_id, record)
            for document_id, record in self.records.items()
            if self._matches(record["metadata"], where)
        ]
        matches.sort(
            key=lambda item: cosine_similarity(
                query_embedding, item[1]["embedding"]
            ),
            reverse=True,
        )
        matches = matches[:n_results]
        return {
            "ids": [[document_id for document_id, _ in matches]],
            "documents": [[record["text"] for _, record in matches]],
            "metadatas": [[record["metadata"] for _, record in matches]],
            "distances": [
                [
                    1.0 - cosine_similarity(query_embedding, record["embedding"])
                    for _, record in matches
                ]
            ],
        }

    def delete(self, where=None):
        self.records = {
            document_id: record
            for document_id, record in self.records.items()
            if not self._matches(record["metadata"], where)
        }


def cosine_similarity(vector_a, vector_b):
    from src.rag import cosine_similarity

    return cosine_similarity(vector_a, vector_b)


@pytest.fixture

def fake_chroma(monkeypatch):
    collection = FakeChromaCollection()
    client = types.SimpleNamespace(
        get_or_create_collection=lambda name: collection
    )
    chromadb_module = types.ModuleType("chromadb")
    chromadb_module.PersistentClient = lambda path: client
    monkeypatch.setitem(sys.modules, "chromadb", chromadb_module)
    return collection


def test_private_resume_chunks_are_isolated_between_sessions(fake_chroma):
    session_a = RAGVectorStore(session_id="session-a")
    session_b = RAGVectorStore(session_id="session-b")

    session_a.add_documents(
        ["shared career guide"],
        [[1.0, 0.0]],
        [{"source_file": "guide.pdf", "source_type": "career_guide"}],
        access_scope="shared",
    )
    session_a.add_documents(
        ["private resume alpha"],
        [[0.9, 0.1]],
        [{"source_file": "alpha.pdf", "source_type": "resume"}],
        access_scope="session",
    )
    session_b.add_documents(
        ["private resume beta"],
        [[0.8, 0.2]],
        [{"source_file": "beta.pdf", "source_type": "resume"}],
        access_scope="session",
    )

    results_a = session_a.query("resume", [1.0, 0.0], n_results=10)
    results_b = session_b.query("resume", [1.0, 0.0], n_results=10)

    assert "shared career guide" in results_a["documents"][0]
    assert "shared career guide" in results_b["documents"][0]
    assert "private resume alpha" in results_a["documents"][0]
    assert "private resume beta" not in results_a["documents"][0]
    assert "private resume beta" in results_b["documents"][0]
    assert "private resume alpha" not in results_b["documents"][0]


def test_deleting_resume_chunks_only_deletes_current_session(fake_chroma):
    session_a = RAGVectorStore(session_id="session-a")
    session_b = RAGVectorStore(session_id="session-b")

    session_a.add_documents(
        ["private resume alpha"],
        [[1.0, 0.0]],
        [{"source_file": "alpha.pdf", "source_type": "resume"}],
        access_scope="session",
    )
    session_b.add_documents(
        ["private resume beta"],
        [[1.0, 0.0]],
        [{"source_file": "beta.pdf", "source_type": "resume"}],
        access_scope="session",
    )

    session_a.delete_resume_chunks()

    results_a = session_a.query("resume", None, n_results=10)
    results_b = session_b.query("resume", None, n_results=10)

    assert "private resume alpha" not in results_a["documents"][0]
    assert "private resume beta" in results_b["documents"][0]


def test_legacy_unscoped_records_are_not_retrieved(fake_chroma):
    fake_chroma.records["legacy-record"] = {
        "text": "legacy resume data without access metadata",
        "embedding": [1.0, 0.0],
        "metadata": {"source_type": "resume", "source_file": "old.pdf"},
    }
    store = RAGVectorStore(session_id="current-session")

    results = store.query("resume", None, n_results=10)

    assert results["documents"][0] == []


def test_repeated_add_uses_deterministic_ids(fake_chroma):
    store = RAGVectorStore(session_id="session-a")
    text = "same indexed career guide chunk"
    metadata = [{"source_file": "guide.pdf", "source_type": "career_guide", "chunk_index": 0}]

    store.add_documents([text], [[1.0, 0.0]], metadata, access_scope="shared")
    initial_count = len(fake_chroma.records)
    store.add_documents([text], [[1.0, 0.0]], metadata, access_scope="shared")

    assert initial_count == 1
    assert len(fake_chroma.records) == 1


def test_caller_cannot_override_private_session_owner(fake_chroma):
    store = RAGVectorStore(session_id="trusted-session")
    store.add_documents(
        ["private document"],
        [[1.0, 0.0]],
        [{"source_type": "resume", "session_id": "attacker-session"}],
        access_scope="session",
    )

    stored = next(iter(fake_chroma.records.values()))
    assert stored["metadata"]["session_id"] == "trusted-session"
    assert stored["metadata"]["access_scope"] == "session"


def test_in_memory_store_filters_private_documents_by_session():
    store = InMemoryStore()
    store.add_documents(
        ["shared guide", "session one resume", "session two resume"],
        [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
        [
            {"access_scope": "shared"},
            {"access_scope": "session", "session_id": "one"},
            {"access_scope": "session", "session_id": "two"},
        ],
        ids=["shared", "private-one", "private-two"],
    )

    visible_to_one = store.visible_documents("one")
    visible_to_two = store.visible_documents("two")

    assert {document["text"] for document in visible_to_one} == {
        "shared guide",
        "session one resume",
    }
    assert {document["text"] for document in visible_to_two} == {
        "shared guide",
        "session two resume",
    }
