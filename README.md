# RAG FastAPI Starter

A small retrieval-augmented generation (RAG) API built with FastAPI. You add documents, then ask questions, and the answers come from those documents with sources attached.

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
docker build -t rag-starter . && docker run -p 8000:8000 -e OPENAI_API_KEY rag-starter
```

## Tests

```bash
python -m pytest -q
```

Tests run on every push through GitHub Actions.

## Project layout

- `app/chunking.py`: splits text into overlapping chunks on word boundaries
- `app/providers.py`: OpenAI provider and a deterministic fake provider for tests
- `app/store.py`: in-memory vector store with cosine similarity search
- `app/main.py`: FastAPI routes

## Roadmap

- [ ] Store vectors in PostgreSQL with pgvector
- [ ] Hybrid search (keyword + vector) with reranking
- [ ] Streaming answers
- [ ] An evaluation set to check answer quality when prompts or models change
