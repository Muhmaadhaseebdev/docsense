"""Find the chunks to answer a question from: vector, keyword or hybrid search, with optional reranking.

Hybrid search runs vector and keyword search separately and merges the two
ranked lists with Reciprocal Rank Fusion (RRF). RRF only looks at each chunk's
position in each list, so it doesn't matter that cosine similarity and keyword
scores are on different scales.

Reranking then asks the provider to score each candidate against the question
directly and keeps the best ones. It sees the question and passage together,
so it is more precise than either search alone, but slower, so it only runs on
a short list of candidates.
"""

from typing import Literal

from app.chunking import Chunk
from app.providers import Provider
from app.store import SearchResult, VectorStore

SearchMode = Literal["vector", "keyword", "hybrid"]

RRF_K = 60  # Damping constant from the original RRF paper; keeps one top rank from dominating.
MAX_CANDIDATES = 20


def reciprocal_rank_fusion(result_lists: list[list[SearchResult]], k: int, rrf_k: int = RRF_K) -> list[SearchResult]:
    """Merge ranked lists: each chunk scores sum(1 / (rrf_k + rank)) over the lists it appears in."""
    scores: dict[Chunk, float] = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            scores[result.chunk] = scores.get(result.chunk, 0.0) + 1.0 / (rrf_k + rank)
    ranked = sorted(scores.items(), key=lambda item: -item[1])[:k]
    return [SearchResult(chunk=chunk, score=score) for chunk, score in ranked]


def rerank(question: str, results: list[SearchResult], provider: Provider, k: int) -> list[SearchResult]:
    """Reorder results by the provider's relevance scores. Ties keep their original order."""
    if not results:
        return []
    scores = provider.rerank(question, [r.chunk.text for r in results])
    order = sorted(range(len(results)), key=lambda i: -scores[i])[:k]
    return [SearchResult(chunk=results[i].chunk, score=float(scores[i])) for i in order]


def retrieve(
    question: str,
    store: VectorStore,
    provider: Provider,
    k: int = 4,
    mode: SearchMode = "vector",
    use_reranker: bool = False,
) -> list[SearchResult]:
    # With reranking, fetch a wider pool so the reranker has something to choose from.
    pool = min(max(k * 3, 10), MAX_CANDIDATES) if use_reranker else k

    if mode == "keyword":
        results = store.keyword_search(question, k=pool)
    else:
        vector_results = store.search(provider.embed([question])[0], k=pool)
        if mode == "vector":
            results = vector_results
        else:
            keyword_results = store.keyword_search(question, k=pool)
            results = reciprocal_rank_fusion([vector_results, keyword_results], k=pool)

    if use_reranker:
        return rerank(question, results, provider, k)
    return results[:k]
