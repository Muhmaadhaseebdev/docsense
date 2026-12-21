import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.chunking import chunk_text
from app.main import app, get_provider, get_store
from app.providers import FakeProvider
from app.store import InMemoryVectorStore


@pytest.fixture
def client():
    store = InMemoryVectorStore()
    app.dependency_overrides[get_provider] = lambda: FakeProvider()
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_chunks_overlap_and_cover_text():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text("doc", text, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].text.split()[0] == "word0"
    assert chunks[-1].text.split()[-1] == "word499"
    # The end of one chunk shows up again at the start of the next.
    assert chunks[0].text.split()[-1] in chunks[1].text


def test_chunking_rejects_bad_settings():
    with pytest.raises(ValueError):
        chunk_text("doc", "text", size=100, overlap=100)


def test_empty_text_gives_no_chunks():
    assert chunk_text("doc", "   ") == []


def test_store_returns_closest_chunk_first():
    provider = FakeProvider()
    chunks = chunk_text("a", "postgres stores rows in tables") + chunk_text("b", "cats sleep most of the day")
    store = InMemoryVectorStore()
    store.add(chunks, provider.embed([c.text for c in chunks]))
    results = store.search(provider.embed(["where do cats sleep"])[0], k=2)
    assert results[0].chunk.doc_id == "b"


def test_reingesting_a_document_replaces_it():
    provider = FakeProvider()
    store = InMemoryVectorStore()
    first = chunk_text("a", "old version")
    store.add(first, provider.embed([c.text for c in first]))
    second = chunk_text("a", "new version")
    store.add(second, provider.embed([c.text for c in second]))
    assert len(store) == 1


def test_search_on_empty_store():
    assert InMemoryVectorStore().search(np.ones(8)) == []


def test_ingest_and_ask(client):
    client.post("/documents", json={"doc_id": "refunds", "text": "Refunds are processed within 5 business days."})
    client.post("/documents", json={"doc_id": "shipping", "text": "Orders ship from our warehouse in Lahore."})

    response = client.post("/ask", json={"question": "How long do refunds take?", "k": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["sources"][0]["doc_id"] == "refunds"
    assert "5 business days" in body["answer"]


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"
