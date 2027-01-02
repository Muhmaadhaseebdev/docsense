"""Server-Sent Events (SSE) for streaming answers.

A stream from /ask/stream is a sequence of events, each written as

    event: <name>
    data: <JSON>

followed by a blank line. The events come in this order:

- `sources`: the passages the answer is based on, sent once before any text
- `token`: a piece of the answer, {"text": "..."}; join them in order to get the full answer
- `done`: the answer is complete
- `error`: the model failed partway through; no `done` follows

Data is always JSON, so newlines inside the answer can't break the SSE framing.
"""

import json
import logging
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)


def sse_event(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def answer_events(sources: list[dict[str, Any]], tokens: Iterator[str]) -> Iterator[str]:
    """Wrap a token stream in SSE events.

    By the time this runs the HTTP 200 has been sent, so a failure can't change the
    status code anymore. Instead it is reported to the client as an `error` event.
    """
    yield sse_event("sources", sources)
    try:
        for text in tokens:
            yield sse_event("token", {"text": text})
    except Exception:
        logger.exception("Answer stream failed")
        yield sse_event("error", {"detail": "The answer could not be completed."})
        return
    yield sse_event("done", {})
