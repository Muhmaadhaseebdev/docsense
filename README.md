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
- `app/store.py`: the store interface and an in-memory store with cosine similarity search
- `app/pg_store.py`: PostgreSQL store using pgvector
- `app/main.py`: FastAPI routes

## Roadmap

- [x] Store vectors in PostgreSQL with pgvector
- [ ] Hybrid search (keyword + vector) with reranking
- [ ] Streaming answers
- [ ] An evaluation set to check answer quality when prompts or models change
