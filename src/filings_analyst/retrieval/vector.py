"""Dense retrieval — cosine similarity over an in-memory embedding matrix.

The corpus is tiny (one filing), so a brute-force numpy matmul is the right tool: no
vector DB, no index build, fully deterministic with the mock embedder. The semantic half
of the hybrid retriever — it catches paraphrases BM25 misses.
"""

from __future__ import annotations

import numpy as np

from filings_analyst.embeddings.base import Embedder
from filings_analyst.models import Chunk


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalized: np.ndarray = mat / norms
    return normalized


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self._matrix = (
            _l2_normalize(embedder.embed([c.text for c in chunks]))
            if chunks
            else np.zeros((0, embedder.dim or 1), dtype=np.float32)
        )

    def scores(self, query: str) -> np.ndarray:
        if self._matrix.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        q = _l2_normalize(self.embedder.embed([query]))[0]
        scores: np.ndarray = (self._matrix @ q).astype(np.float32)
        return scores
