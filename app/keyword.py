"""Keyword scoring with BM25, used by the in-memory store.

Vector search is good at meaning but can miss exact terms such as product
codes, names or error messages. BM25 ranks chunks by how often the query's
words appear in them, giving more weight to rare words and less to long chunks.
"""

import math
import re
from collections import Counter

_WORD = re.compile(r"\w+")

# Very common words carry no signal for keyword matching.
STOPWORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or that the this to was what when where "
    "which who why will with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words, without punctuation or stopwords."""
    return [word for word in _WORD.findall(text.lower()) if word not in STOPWORDS]


def bm25_scores(query: str, documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Score each tokenized document against the query. Higher is better; 0 means no shared words."""
    terms = set(tokenize(query))
    if not terms or not documents:
        return [0.0] * len(documents)

    n_docs = len(documents)
    avg_len = sum(len(doc) for doc in documents) / n_docs or 1.0
    doc_freq = Counter(term for doc in documents for term in set(doc) if term in terms)
    idf = {term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()}

    scores = []
    for doc in documents:
        counts = Counter(doc)
        length_norm = k1 * (1 - b + b * len(doc) / avg_len)
        scores.append(
            sum(idf[t] * counts[t] * (k1 + 1) / (counts[t] + length_norm) for t in idf if counts[t])
        )
    return scores
