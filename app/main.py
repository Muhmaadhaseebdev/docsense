"""FastAPI app: ingest documents, then ask questions answered from them."""

import os
from functools import lru_cache

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.chunking import chunk_text
from app.providers import FakeProvider, OpenAIProvider, Provider
from app.retrieval import SearchMode, retrieve
from app.store import InMemoryVectorStore, SearchResult, VectorStore
from app.streaming import answer_events

app = FastAPI(title="DocSense", version="0.1.0")


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


class IngestResponse(BaseModel):
    doc_id: str
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=4, ge=1, le=20)
    mode: SearchMode = Field(default="vector", description="vector, keyword, or hybrid (both, merged)")
    rerank: bool = Field(default=False, description="Rescore a wider pool of candidates before keeping the top k")


class Source(BaseModel):
    doc_id: str
    chunk: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@lru_cache
def get_provider() -> Provider:
    if os.getenv("OPENAI_API_KEY"):
        return OpenAIProvider()
    return FakeProvider()


@lru_cache
def get_store() -> VectorStore:
    """Use PostgreSQL when DATABASE_URL is set, otherwise keep vectors in memory."""
    dsn = os.getenv("DATABASE_URL")
    if dsn:
        from app.pg_store import PgVectorStore

        return PgVectorStore(dsn)
    return InMemoryVectorStore()


@app.get("/health")
def health(store: VectorStore = Depends(get_store)) -> dict:
    return {"status": "ok", "chunks": len(store)}


@app.post("/documents", response_model=IngestResponse)
def ingest(
    body: IngestRequest,
    provider: Provider = Depends(get_provider),
    store: VectorStore = Depends(get_store),
) -> IngestResponse:
    chunks = chunk_text(body.doc_id, body.text)
    if chunks:
        store.add(chunks, provider.embed([chunk.text for chunk in chunks]))
    return IngestResponse(doc_id=body.doc_id, chunks=len(chunks))


def to_sources(results: list[SearchResult]) -> list[Source]:
    return [
        Source(doc_id=r.chunk.doc_id, chunk=r.chunk.index, score=round(r.score, 4), text=r.chunk.text) for r in results
    ]


@app.post("/ask", response_model=AskResponse)
def ask(
    body: AskRequest,
    provider: Provider = Depends(get_provider),
    store: VectorStore = Depends(get_store),
) -> AskResponse:
    results = retrieve(body.question, store, provider, k=body.k, mode=body.mode, use_reranker=body.rerank)
    answer = provider.answer(body.question, [r.chunk.text for r in results])
    return AskResponse(answer=answer, sources=to_sources(results))


@app.post("/ask/stream", response_class=StreamingResponse)
def ask_stream(
    body: AskRequest,
    provider: Provider = Depends(get_provider),
    store: VectorStore = Depends(get_store),
) -> StreamingResponse:
    """Same as /ask, but sends the answer as Server-Sent Events while the model writes it."""
    # Retrieval runs before the response starts, so a failure here is still a normal HTTP error.
    results = retrieve(body.question, store, provider, k=body.k, mode=body.mode, use_reranker=body.rerank)
    sources = [source.model_dump() for source in to_sources(results)]
    tokens = provider.stream_answer(body.question, [r.chunk.text for r in results])
    return StreamingResponse(
        answer_events(sources, tokens),
        media_type="text/event-stream",
        # Stop proxies such as nginx from buffering the stream into one late response.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
