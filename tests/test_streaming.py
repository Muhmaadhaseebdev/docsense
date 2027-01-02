import json
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_provider, get_store
from app.providers import FakeProvider, OpenAIProvider
from app.store import InMemoryVectorStore
from app.streaming import answer_events, sse_event


def parse_sse(body: str) -> list[tuple[str, dict | list]]:
    """Turn an SSE body into (event, data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def client():
    store = InMemoryVectorStore()
    app.dependency_overrides[get_provider] = lambda: FakeProvider()
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_fake_provider_stream_joins_to_full_answer():
    provider = FakeProvider()
    context = ["Refunds are processed within 5 business days."]
    pieces = list(provider.stream_answer("How long?", context))
    assert len(pieces) > 1
    assert "".join(pieces) == provider.answer("How long?", context)


def test_fake_provider_stream_without_context():
    assert "".join(FakeProvider().stream_answer("Anything?", [])) == "I don't know."


def test_sse_event_keeps_newlines_inside_json():
    event = sse_event("token", {"text": "line one\n\nline two"})
    assert event.count("\n\n") == 1 and event.endswith("\n\n")
    assert parse_sse(event) == [("token", {"text": "line one\n\nline two"})]


def test_stream_endpoint_sends_sources_then_tokens_then_done(client):
    client.post("/documents", json={"doc_id": "refunds", "text": "Refunds are processed within 5 business days."})
    client.post("/documents", json={"doc_id": "shipping", "text": "Orders ship from our warehouse in Lahore."})

    response = client.post("/ask/stream", json={"question": "How long do refunds take?", "k": 1})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources" and names[-1] == "done"
    assert set(names[1:-1]) == {"token"}

    sources = events[0][1]
    assert sources[0]["doc_id"] == "refunds"
    answer = "".join(data["text"] for name, data in events if name == "token")
    assert "5 business days" in answer


def test_stream_matches_non_streaming_answer(client):
    client.post("/documents", json={"doc_id": "refunds", "text": "Refunds are processed within 5 business days."})
    request = {"question": "refunds", "mode": "hybrid", "rerank": True}

    plain = client.post("/ask", json=request).json()
    events = parse_sse(client.post("/ask/stream", json=request).text)
    assert "".join(data["text"] for name, data in events if name == "token") == plain["answer"]
    assert events[0][1] == plain["sources"]


def test_stream_validates_input_before_streaming(client):
    assert client.post("/ask/stream", json={"question": ""}).status_code == 422


def test_failure_mid_stream_becomes_error_event():
    def broken() -> Iterator[str]:
        yield "Partial "
        raise RuntimeError("connection dropped")

    events = parse_sse("".join(answer_events([], broken())))
    assert [name for name, _ in events] == ["sources", "token", "error"]


def test_openai_stream_skips_empty_deltas():
    """Role-only deltas and the final usage event have no text and must not become tokens."""

    def chunk(content: str | None, has_choice: bool = True) -> SimpleNamespace:
        choices = [SimpleNamespace(delta=SimpleNamespace(content=content))] if has_choice else []
        return SimpleNamespace(choices=choices)

    fake_stream = [chunk(None), chunk("Refunds take "), chunk("5 days [1]."), chunk(None, has_choice=False)]
    calls = {}

    def create(**kwargs):
        calls.update(kwargs)
        return iter(fake_stream)

    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.chat_model = "test-model"
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    assert list(provider.stream_answer("How long?", ["Refunds take 5 days."])) == ["Refunds take ", "5 days [1]."]
    assert calls["stream"] is True
    assert "[1] Refunds take 5 days." in calls["messages"][1]["content"]
