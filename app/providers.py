"""LLM and embedding providers.

The app only depends on the `Provider` protocol, so the OpenAI client can be
swapped for another model provider, or for a fake one in tests.
"""

import hashlib
import json
import os
from collections.abc import Iterator
from typing import Protocol

import numpy as np

from app.keyword import tokenize


class Provider(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...

    def answer(self, question: str, context: list[str]) -> str: ...

    def stream_answer(self, question: str, context: list[str]) -> Iterator[str]:
        """Yield the answer in pieces as the model writes it. Joined together they equal `answer`."""
        ...

    def rerank(self, question: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage, higher meaning more useful for answering the question."""
        ...


SYSTEM_PROMPT = (
    "Answer the question using only the numbered context passages. "
    "Cite passages like [1]. If the context does not contain the answer, say you don't know."
)

RERANK_PROMPT = (
    "Rate how useful each numbered passage is for answering the question, from 0 (irrelevant) "
    'to 10 (answers it directly). Reply with JSON only: {"scores": [one number per passage, in order]}.'
)


class OpenAIProvider:
    def __init__(self, chat_model: str | None = None, embed_model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI()
        self.chat_model = chat_model or os.getenv("CHAT_MODEL", "gpt-4o-mini")
        self.embed_model = embed_model or os.getenv("EMBED_MODEL", "text-embedding-3-small")

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.embed_model, input=texts)
        return np.array([item.embedding for item in response.data], dtype=np.float32)

    def answer(self, question: str, context: list[str]) -> str:
        response = self.client.chat.completions.create(
            model=self.chat_model, temperature=0, messages=answer_messages(question, context)
        )
        return response.choices[0].message.content or ""

    def stream_answer(self, question: str, context: list[str]) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.chat_model, temperature=0, messages=answer_messages(question, context), stream=True
        )
        for event in stream:
            # The last event can arrive with no choices, and role-only deltas carry no content.
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content

    def rerank(self, question: str, passages: list[str]) -> list[float]:
        """Score all passages in one chat call. Falls back to the incoming order if the reply can't be used."""
        numbered = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(passages))
        response = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": RERANK_PROMPT},
                {"role": "user", "content": f"Question: {question}\n\nPassages:\n{numbered}"},
            ],
        )
        return parse_rerank_scores(response.choices[0].message.content or "", len(passages))


def answer_messages(question: str, context: list[str]) -> list[dict[str, str]]:
    """Chat messages asking the model to answer from numbered passages. Shared by `answer` and `stream_answer`."""
    passages = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(context))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{passages}\n\nQuestion: {question}"},
    ]


def parse_rerank_scores(reply: str, count: int) -> list[float]:
    """Read {"scores": [...]} from a model reply; on anything unexpected keep the original order."""
    try:
        scores = [float(x) for x in json.loads(reply)["scores"]]
        if len(scores) == count:
            return scores
    except (ValueError, TypeError, KeyError):
        pass
    return [float(count - i) for i in range(count)]


class FakeProvider:
    """Deterministic provider for tests and local runs without an API key.

    Embeddings are bag-of-words vectors hashed into a fixed size, so texts that
    share words end up close together.
    """

    dim = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                word = word.strip(".,!?;:\"'()")
                if word:
                    bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                    vectors[row, bucket] += 1.0
        return vectors

    def answer(self, question: str, context: list[str]) -> str:
        if not context:
            return "I don't know."
        return f"Based on [1]: {context[0]}"

    def stream_answer(self, question: str, context: list[str]) -> Iterator[str]:
        """Yield the same answer one word at a time, keeping the spaces so the pieces join back exactly."""
        text = self.answer(question, context)
        words = text.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "

    def rerank(self, question: str, passages: list[str]) -> list[float]:
        """Share of the question's words that appear in each passage."""
        terms = set(tokenize(question))
        if not terms:
            return [0.0] * len(passages)
        return [len(terms & set(tokenize(passage))) / len(terms) for passage in passages]
