"""Split documents into overlapping chunks so retrieval keeps nearby context."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str


def chunk_text(doc_id: str, text: str, size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Split text into chunks of roughly `size` characters, breaking on whitespace.

    Each chunk repeats the last `overlap` characters of the previous one, so a
    sentence that falls on a boundary still appears whole in at least one chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")

    text = " ".join(text.split())
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Step back to the last space so we don't cut a word in half.
            space = text.rfind(" ", start, end)
            if space > start:
                end = space
        chunks.append(Chunk(doc_id=doc_id, index=len(chunks), text=text[start:end].strip()))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
