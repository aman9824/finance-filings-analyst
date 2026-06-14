"""Deterministic, dependency-light embedder for offline use, demo and CI.

Implements the *hashing trick*: each token is hashed into one of ``dim`` buckets and
its sublinear term frequency is accumulated, then the vector is L2-normalized. This is a
real bag-of-words vector space — documents sharing vocabulary land near each other under
cosine similarity — with zero model, zero network, and identical output on every run.

It is not semantically smart (no synonyms). It exists so the dense-retrieval path is
exercisable without credentials; :class:`~filings_analyst.embeddings.vertex.VertexEmbedder`
provides real semantic embeddings for Aman's runtime.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

from filings_analyst.embeddings.base import Embedder

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class MockEmbedder(Embedder):
    name = "mock"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token, count in Counter(_tokenize(text)).items():
            vec[self._bucket(token)] += 1.0 + math.log(count)  # sublinear TF
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts])
