"""PostgreSQL vector store using the pgvector extension.

Chunks live in one table with their embeddings, so data survives restarts and
can be shared by several API instances. Similarity search runs in the database
with pgvector's cosine distance operator (<=>). Keyword search uses PostgreSQL's
built-in full-text search on a generated tsvector column with a GIN index.
"""

import numpy as np
import psycopg

from app.chunking import Chunk
from app.store import SearchResult

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    doc_id     TEXT    NOT NULL,
    chunk_idx  INTEGER NOT NULL,
    text       TEXT    NOT NULL,
    embedding  vector  NOT NULL,
    PRIMARY KEY (doc_id, chunk_idx)
);
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
"""

# plainto_tsquery joins words with AND, so a chunk would need every word of the
# question. Swapping the operator to OR lets ts_rank_cd reward partial matches.
KEYWORD_QUERY = """
WITH q AS (SELECT replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery AS query)
SELECT doc_id, chunk_idx, text, ts_rank_cd(tsv, q.query) AS score
FROM chunks, q
WHERE tsv @@ q.query
ORDER BY score DESC, doc_id, chunk_idx
LIMIT %s
"""


def _to_vector_literal(vector: np.ndarray) -> str:
    """Format a vector the way pgvector parses it: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{float(x):.7g}" for x in vector) + "]"


class PgVectorStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute(SCHEMA)

    def __len__(self) -> int:
        with psycopg.connect(self.dsn) as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        doc_ids = sorted({chunk.doc_id for chunk in chunks})
        rows = [
            (chunk.doc_id, chunk.index, chunk.text, _to_vector_literal(vector))
            for chunk, vector in zip(chunks, vectors)
        ]
        # One transaction, so a document is never half replaced.
        with psycopg.connect(self.dsn) as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ANY(%s)", (doc_ids,))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (doc_id, chunk_idx, text, embedding) VALUES (%s, %s, %s, %s::vector)",
                    rows,
                )

    def search(self, query_vector: np.ndarray, k: int = 4, min_score: float = 0.0) -> list[SearchResult]:
        query = _to_vector_literal(query_vector)
        with psycopg.connect(self.dsn) as conn:
            rows = conn.execute(
                """
                SELECT doc_id, chunk_idx, text, 1 - (embedding <=> %s::vector) AS score
                FROM chunks
                WHERE vector_dims(embedding) = vector_dims(%s::vector)
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query, query, query, k),
            ).fetchall()
        return [
            SearchResult(chunk=Chunk(doc_id=doc_id, index=idx, text=text), score=float(score))
            for doc_id, idx, text, score in rows
            if score is not None and score > min_score
        ]

    def keyword_search(self, query: str, k: int = 4) -> list[SearchResult]:
        with psycopg.connect(self.dsn) as conn:
            rows = conn.execute(KEYWORD_QUERY, (query, k)).fetchall()
        return [
            SearchResult(chunk=Chunk(doc_id=doc_id, index=idx, text=text), score=float(score))
            for doc_id, idx, text, score in rows
        ]
