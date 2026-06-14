"""Lexical retrieval (BM25 Okapi).

Exact-term matching is disproportionately useful on filings — analysts query for precise
phrases ("net revenue", "operating margin", "Item 1A") where keyword overlap beats fuzzy
semantics. BM25 is the lexical half of the hybrid retriever.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from filings_analyst.models import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        corpus = [tokenize(c.text) for c in chunks]
        # BM25Okapi requires a non-empty corpus; guard the empty-document case.
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def scores(self, query: str) -> np.ndarray:
        if self._bm25 is None:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
