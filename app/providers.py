"""LLM and embedding providers.

The app only depends on the `Provider` protocol, so the OpenAI client can be
swapped for another model provider, or for a fake one in tests.
"""

import hashlib
import os
from typing import Protocol

import numpy as np


class Provider(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...

    def answer(self, question: str, context: list[str]) -> str: ...


SYSTEM_PROMPT = (
    "Answer the question using only the numbered context passages. "
    "Cite passages like [1]. If the context does not contain the answer, say you don't know."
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
        passages = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(context))
        response = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{passages}\n\nQuestion: {question}"},
            ],
        )
        return response.choices[0].message.content or ""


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
