"""Behaviour every vector store must share, run against each available backend.

The PostgreSQL tests run when TEST_DATABASE_URL points at a database with the
pgvector extension available (CI provides one); otherwise they are skipped.
"""

import os

import numpy as np
import pytest

from app.chunking import chunk_text
from app.providers import FakeProvider
from app.store import InMemoryVectorStore

PG_DSN = os.getenv("TEST_DATABASE_URL")


def _memory_store():
    return InMemoryVectorStore()


def _pg_store():
    import psycopg

    from app.pg_store import PgVectorStore

    store = PgVectorStore(PG_DSN)
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        conn.execute("TRUNCATE chunks")
    return store


@pytest.fixture(
    params=[
        pytest.param(_memory_store, id="memory"),
        pytest.param(
            _pg_store,
            id="postgres",
            marks=pytest.mark.skipif(not PG_DSN, reason="TEST_DATABASE_URL not set"),
        ),
    ]
)
def store(request):
    return request.param()


provider = FakeProvider()


def _add(store, doc_id, text):
    chunks = chunk_text(doc_id, text)
    store.add(chunks, provider.embed([c.text for c in chunks]))


def test_closest_chunk_comes_first(store):
    _add(store, "a", "postgres stores rows in tables")
    _add(store, "b", "cats sleep most of the day")
    results = store.search(provider.embed(["where do cats sleep"])[0], k=2)
    assert results[0].chunk.doc_id == "b"
    assert results[0].score > 0


def test_readding_a_document_replaces_it(store):
    _add(store, "a", "old version")
    _add(store, "a", "new version")
    assert len(store) == 1
    results = store.search(provider.embed(["new version"])[0], k=5)
    assert [r.chunk.text for r in results] == ["new version"]


def test_k_limits_results(store):
    for i in range(5):
        _add(store, f"doc{i}", f"shared words document {i}")
    assert len(store.search(provider.embed(["shared words"])[0], k=3)) == 3


def test_empty_store_returns_nothing(store):
    assert store.search(np.ones(provider.dim, dtype=np.float32)) == []


def test_mismatched_lengths_are_rejected(store):
    with pytest.raises(ValueError):
        store.add(chunk_text("a", "some text"), np.ones((2, provider.dim)))
