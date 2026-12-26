import pytest
from fastapi.testclient import TestClient

from app.chunking import Chunk, chunk_text
from app.keyword import bm25_scores, tokenize
from app.main import app, get_provider, get_store
from app.providers import FakeProvider, parse_rerank_scores
from app.retrieval import reciprocal_rank_fusion, retrieve
from app.store import InMemoryVectorStore, SearchResult


def _result(doc_id: str, score: float = 1.0) -> SearchResult:
    return SearchResult(chunk=Chunk(doc_id=doc_id, index=0, text=doc_id), score=score)


def test_tokenize_drops_punctuation_and_stopwords():
    assert tokenize("What is the refund window, for order E4021?") == ["refund", "window", "order", "e4021"]


def test_bm25_prefers_rare_terms():
    docs = [tokenize(t) for t in ["deploy error", "deploy error E4021", "deploy ok", "deploy slow"]]
    scores = bm25_scores("deploy E4021", docs)
    assert max(range(len(docs)), key=lambda i: scores[i]) == 1
    assert bm25_scores("unrelated", docs) == [0.0] * 4


def test_rrf_rewards_chunks_found_by_both_searches():
    vector = [_result("a"), _result("b"), _result("c")]
    keyword = [_result("c"), _result("d")]
    fused = reciprocal_rank_fusion([vector, keyword], k=4)
    # c is third and first, which beats a being first in only one list.
    assert [r.chunk.doc_id for r in fused] == ["c", "a", "b", "d"]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_respects_k():
    assert len(reciprocal_rank_fusion([[_result("a"), _result("b")]], k=1)) == 1


def test_parse_rerank_scores_falls_back_to_original_order():
    assert parse_rerank_scores('{"scores": [2, 9, 5]}', 3) == [2.0, 9.0, 5.0]
    assert parse_rerank_scores('{"scores": [1]}', 3) == [3.0, 2.0, 1.0]
    assert parse_rerank_scores("not json", 2) == [2.0, 1.0]


@pytest.fixture
def store():
    store = InMemoryVectorStore()
    provider = FakeProvider()
    docs = {
        "log": "Deploy log: the build stopped with error E4021 after the database migration "
        "timed out on the staging server while the team was running the nightly release job.",
        "errors": "An error page is shown when an error happens.",
        "pricing": "Plans start at ten dollars per month.",
    }
    for doc_id, text in docs.items():
        chunks = chunk_text(doc_id, text)
        store.add(chunks, provider.embed([c.text for c in chunks]))
    return store


def _top(store, mode, use_reranker=False, k=1):
    results = retrieve("error E4021", store, FakeProvider(), k=k, mode=mode, use_reranker=use_reranker)
    return [r.chunk.doc_id for r in results]


def test_vector_search_alone_misses_the_exact_code(store):
    # The short chunk that repeats "error" looks closer to the embedding.
    assert _top(store, "vector") == ["errors"]


def test_keyword_search_finds_the_exact_code(store):
    assert _top(store, "keyword") == ["log"]


def test_hybrid_search_includes_both_signals(store):
    assert set(_top(store, "hybrid", k=2)) == {"log", "errors"}


def test_reranking_puts_the_best_passage_first(store):
    assert _top(store, "hybrid", use_reranker=True) == ["log"]


def test_ask_accepts_search_mode_and_rerank(store):
    app.dependency_overrides[get_provider] = lambda: FakeProvider()
    app.dependency_overrides[get_store] = lambda: store
    try:
        client = TestClient(app)
        body = client.post("/ask", json={"question": "error E4021", "k": 1, "mode": "hybrid", "rerank": True}).json()
        assert body["sources"][0]["doc_id"] == "log"
        assert client.post("/ask", json={"question": "x", "mode": "fuzzy"}).status_code == 422
    finally:
        app.dependency_overrides.clear()
