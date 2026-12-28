"""Vector stores. The in-memory store is the default; see pg_store.py for PostgreSQL."""

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.chunking import Chunk
from app.keyword import bm25_scores, tokenize


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """What the API needs from a store. Adding a document replaces earlier chunks with the same doc_id."""

    def __len__(self) -> int: ...

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, query_vector: np.ndarray, k: int = 4, min_score: float = 0.0) -> list[SearchResult]: ...

    def keyword_search(self, query: str, k: int = 4) -> list[SearchResult]:
        """Rank chunks by the query's words alone. Only chunks sharing a word with the query are returned."""
        ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._tokens: list[list[str]] = []
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        normalized = _normalize(vectors)
        with self._lock:
            # Replace any earlier version of the same document.
            doc_ids = {chunk.doc_id for chunk in chunks}
            keep = [i for i, chunk in enumerate(self._chunks) if chunk.doc_id not in doc_ids]
            self._chunks = [self._chunks[i] for i in keep] + list(chunks)
            self._tokens = [self._tokens[i] for i in keep] + [tokenize(chunk.text) for chunk in chunks]
            if self._vectors is None or not keep:
                self._vectors = normalized
            else:
                self._vectors = np.vstack([self._vectors[keep], normalized])

    def search(self, query_vector: np.ndarray, k: int = 4, min_score: float = 0.0) -> list[SearchResult]:
        with self._lock:
            if self._vectors is None or not self._chunks:
                return []
            query = _normalize(query_vector.reshape(1, -1))[0]
            scores = self._vectors @ query
            top = np.argsort(-scores)[:k]
            return [
                SearchResult(chunk=self._chunks[i], score=float(scores[i]))
                for i in top
                if scores[i] > min_score
            ]

    def keyword_search(self, query: str, k: int = 4) -> list[SearchResult]:
        with self._lock:
            scores = bm25_scores(query, self._tokens)
            top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
            return [SearchResult(chunk=self._chunks[i], score=scores[i]) for i in top if scores[i] > 0]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms
