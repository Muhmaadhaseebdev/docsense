# DocSense

Ask questions about your own documents and get answers with the sources they came from. DocSense is a retrieval-augmented generation (RAG) API built with FastAPI.

## How it works

1. `POST /documents` splits the text into overlapping chunks and stores an embedding for each one.
2. `POST /ask` embeds the question, finds the closest chunks by cosine similarity and passes them to the LLM, which is told to answer only from that context and cite it.

Uploading a document again with the same `doc_id` replaces the old version.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # optional
uvicorn app.main:app --reload
```

Without `OPENAI_API_KEY` the app uses a built-in fake provider, so you can try the whole flow locally without an API key.

```bash
curl -X POST localhost:8000/documents -H 'Content-Type: application/json' \
  -d '{"doc_id": "refunds", "text": "Refunds are processed within 5 business days."}'

curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How long do refunds take?"}'
```

With Docker:

```bash
docker build -t docsense . && docker run -p 8000:8000 -e OPENAI_API_KEY docsense
```

## Hybrid search and reranking

Vector search finds passages with similar meaning, but it can miss exact terms like error codes, product names or IDs. `/ask` takes two optional fields to fix that:

- `mode`: `vector` (default), `keyword`, or `hybrid`. Keyword search uses BM25 in memory and PostgreSQL full-text search with a GIN index when `DATABASE_URL` is set. Hybrid runs both and merges the two ranked lists with Reciprocal Rank Fusion, which only uses each passage's rank, so the different score scales don't need to be matched.
- `rerank`: when `true`, DocSense pulls a wider pool of candidates (3 × `k`, at least 10, at most 20) and asks the provider to score each one against the question before keeping the top `k`. With OpenAI this is one extra chat call; the fake provider scores by word overlap.

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What does error E4021 mean?", "mode": "hybrid", "rerank": true}'
```

The `score` on each source depends on the last step that ranked it: cosine similarity for `vector`, a keyword score for `keyword`, the fused RRF score for `hybrid`, and the reranker's score when `rerank` is on.

## Streaming answers

`POST /ask/stream` takes the same body as `/ask` but sends the answer as [Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events) while the model writes it, so a chat UI can show text right away instead of waiting for the whole reply.

```bash
curl -N -X POST localhost:8000/ask/stream -H 'Content-Type: application/json' \
  -d '{"question": "How long do refunds take?"}'
```

The stream is a series of events, each with a JSON `data` line:

1. `sources`: the passages the answer is based on (the same list `/ask` returns), sent once before any text
2. `token`: a piece of the answer, `{"text": "..."}`; join them in order to get the full answer
3. `done`: the answer is complete

Retrieval runs before the stream starts, so bad input or a failed search still returns a normal HTTP error. If the model fails partway through, the status code has already been sent, so the stream ends with an `error` event instead of `done`. With OpenAI the tokens come straight from the chat completion stream; the fake provider sends its answer one word at a time.

## Store vectors in PostgreSQL

By default vectors are kept in memory and are lost when the app restarts. Set `DATABASE_URL` to store them in PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension instead. Similarity search then runs inside the database using cosine distance.

The quickest way is Docker Compose, which starts PostgreSQL with pgvector and the API together:

```bash
docker compose up --build
```

To use your own database, point `DATABASE_URL` at it. The app creates the extension and the `chunks` table on startup:

```bash
export DATABASE_URL=postgresql://user:password@localhost:5432/docsense
uvicorn app.main:app --reload
```

## Tests

```bash
python -m pytest -q
```

The store tests run against PostgreSQL too when `TEST_DATABASE_URL` is set; otherwise they are skipped. GitHub Actions runs everything on every push, with a pgvector service container.

## Project layout

- `app/chunking.py`: splits text into overlapping chunks on word boundaries
- `app/providers.py`: OpenAI provider and a deterministic fake provider for tests
- `app/store.py`: the store interface and an in-memory store with cosine similarity and BM25 keyword search
- `app/pg_store.py`: PostgreSQL store using pgvector and full-text search
- `app/keyword.py`: tokenizing and BM25 scoring
- `app/retrieval.py`: vector, keyword and hybrid retrieval, Reciprocal Rank Fusion and reranking
- `app/streaming.py`: Server-Sent Events formatting for `/ask/stream`
- `app/main.py`: FastAPI routes

## Roadmap

- [x] Store vectors in PostgreSQL with pgvector
- [x] Hybrid search (keyword + vector) with reranking
- [x] Streaming answers
- [ ] An evaluation set to check answer quality when prompts or models change
