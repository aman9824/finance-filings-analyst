"""Hybrid retrieval via Reciprocal Rank Fusion (RRF).

BM25 and cosine produce scores on incomparable scales, so we fuse by *rank*, not raw
score: each chunk's contribution from a method is ``weight / (K + rank)``. RRF is robust,
parameter-light, and avoids brittle score normalization. ``bm25_weight`` slides the
balance between lexical and semantic; ``K`` damps the influence of low ranks.

Reference: Cormack, Clarke & Buettcher (2009), "Reciprocal Rank Fusion".
"""

from __future__ import annotations

import numpy as np

from filings_analyst.embeddings.base import Embedder
from filings_analyst.models import Chunk, ScoredChunk
from filings_analyst.retrieval.bm25 import BM25Index
from filings_analyst.retrieval.vector import VectorIndex

_RRF_K = 60


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Map scores → 0-based rank (rank 0 = highest score)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    return ranks


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.vector = VectorIndex(chunks, embedder)

    def retrieve(
        self, query: str, top_k: int = 5, bm25_weight: float = 0.5
    ) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        bm25_scores = self.bm25.scores(query)
        vec_scores = self.vector.scores(query)
        bm25_ranks = _ranks(bm25_scores)
        vec_ranks = _ranks(vec_scores)

        w_lex = bm25_weight
        w_vec = 1.0 - bm25_weight
        fused = w_lex / (_RRF_K + bm25_ranks) + w_vec / (_RRF_K + vec_ranks)

        top = np.argsort(-fused, kind="stable")[:top_k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(fused[i])) for i in top]
